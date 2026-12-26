from collections.abc import Callable
from typing import Tuple

import chex
import jax
import optax
from jax.custom_batching import sequential_vmap
from flax import struct
from flax.training.train_state import TrainState
import jax.numpy as jnp
from rejax import Algorithm
from rejax.algos.algorithm import register_init
from rejax.algos.mixins import OnPolicyMixin, EpsilonGreedyMixin

from flax import linen as nn
from rejax.algos.pqn import TargetMinibatch, Trajectory
from rejax.networks import DiscreteQNetwork


class Agent(nn.Module):
    action_dim: int
    features_list: Tuple[int] = (32, 64, 64)
    kernel_sizes: Tuple[Tuple[int, int] | int] = ((8, 4), (4, 4), (3, 3))
    strides_list: Tuple[Tuple[int, int] | int] = ((4, 2), (2, 2), (2, 2))
    activation: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    hidden_layer_sizes: Tuple[int] = (128,)

    def setup(self) -> None:
        # Observations are (frames, height, width), and flax's Conv reads the
        # last axis as channels: the frames go last.
        layers = [lambda x: jnp.moveaxis(x, -3, -1)]

        for features, kernel_size, strides in zip(self.features_list, self.kernel_sizes, self.strides_list):
            layers.append(nn.Conv(features=features, kernel_size=kernel_size, strides=strides))
            layers.append(self.activation)
        layers.append(lambda x: x.reshape(x.shape[0], -1))

        self.features = nn.Sequential(layers)

        # Use LayerNorm + relu activation like original PQN
        self.q_network = DiscreteQNetwork(
            action_dim=self.action_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=lambda x: nn.relu(nn.LayerNorm()(x)),
        )

    def __call__(self, obs):
        features = self.features(obs)
        return self.q_network(features)

    def act(self, obs, rng, epsilon):
        q_values = self(obs)
        # Epsilon-greedy action selection
        greedy_action = jnp.argmax(q_values, axis=-1)
        random_action = jax.random.randint(
            rng, shape=greedy_action.shape, minval=0, maxval=self.action_dim
        )
        choose_random = jax.random.uniform(rng, shape=greedy_action.shape) < epsilon
        return jnp.where(choose_random, random_action, greedy_action)

    def take(self, obs, action):
        q_values = self(obs)
        return jnp.take_along_axis(q_values, action[..., None], axis=-1).squeeze(-1)


class PQNOctax(OnPolicyMixin, EpsilonGreedyMixin, Algorithm):
    agent: nn.Module = struct.field(pytree_node=False, default=None)
    num_epochs: int = struct.field(pytree_node=False, default=1)
    td_lambda: chex.Scalar = struct.field(pytree_node=True, default=0.9)

    def make_act(self, ts):
        def act(obs, rng):
            obs = jnp.expand_dims(obs, 0)
            action = self.agent.apply(
                ts.agent_ts.params, obs, rng, epsilon=0.005, method="act"
            )
            return jnp.squeeze(action)

        return act

    @classmethod
    def create_agent(cls, config, env, env_params):
        agent_kwargs = config.pop("agent_kwargs", {})
        if "activation" in agent_kwargs:
            agent_kwargs["activation"] = getattr(nn, agent_kwargs["activation"])
        return Agent(action_dim=env.action_space(env_params).n, **agent_kwargs)

    @register_init
    def initialize_network_params(self, rng):
        obs_ph = jnp.empty([1, *self.env.observation_space(self.env_params).shape])
        agent_params = self.agent.init(rng, obs_ph)

        tx = optax.chain(
            optax.clip(self.max_grad_norm),
            optax.adam(learning_rate=self.learning_rate),
        )

        return {"agent_ts": TrainState.create(apply_fn=(), params=agent_params, tx=tx)}

    def train_iteration(self, ts):
        epsilon = self.epsilon_schedule(ts.global_step)
        ts, trajectories = self.collect_trajectories(ts, epsilon)
        # Under vmap over seeds, learn one seed after another: on GPU, the gradients of
        # convolutions are much slower under vmap than in a loop.
        return sequential_vmap(type(self).learn)(self, ts, trajectories)

    def learn(self, ts, trajectories):
        """Update the networks on the trajectories of one iteration."""
        max_last_q = self.agent.apply(ts.agent_ts.params, ts.last_obs).max(axis=1)
        max_last_q = jnp.where(ts.last_done, 0, max_last_q)
        targets = self.calculate_targets(trajectories, max_last_q)

        def update_epoch(ts, unused):
            rng, minibatch_rng = jax.random.split(ts.rng)
            ts = ts.replace(rng=rng)

            batch = TargetMinibatch(trajectories, targets)
            minibatches = self.shuffle_and_split(batch, minibatch_rng)
            ts, _ = jax.lax.scan(
                lambda ts, mbs: (self.update(ts, mbs), None),
                ts,
                minibatches,
            )
            return ts, None

        ts, _ = jax.lax.scan(update_epoch, ts, None, self.num_epochs)
        return ts

    def collect_trajectories(self, ts, epsilon):
        def env_step(ts, unused):
            rng, new_rng = jax.random.split(ts.rng)
            ts = ts.replace(rng=rng)
            rng_action, rng_step = jax.random.split(new_rng)

            action = self.agent.apply(
                ts.agent_ts.params, ts.last_obs, rng_action, epsilon=epsilon, method="act"
            )

            rng_step = jax.random.split(rng_step, self.num_envs)
            transition = self.vmap_step(rng_step, ts.env_state, action, self.env_params)
            next_obs, env_state, reward, done, _ = transition
            next_q = self.agent.apply(ts.agent_ts.params, next_obs)

            # Return updated state and transition
            transition = Trajectory(ts.last_obs, action, next_q, reward, done)
            ts = ts.replace(
                env_state=env_state,
                last_obs=next_obs,
                last_done=done,
                global_step=ts.global_step + self.num_envs,
            )
            return ts, transition

        ts, trajectories = jax.lax.scan(env_step, ts, None, self.num_steps)
        return ts, trajectories

    def calculate_targets(self, trajectories, max_last_q):
        def get_target(lambda_return_and_next_q, t):
            lambda_return, next_q = lambda_return_and_next_q
            return_bootstrap = next_q + self.td_lambda * (lambda_return - next_q)
            lambda_return = t.reward + (1 - t.done) * self.gamma * (return_bootstrap)
            max_next_q = t.next_q.max(axis=1)
            return (lambda_return, max_next_q), lambda_return

        max_last_q = jnp.where(trajectories.done[-1], 0, max_last_q)
        lambda_returns = trajectories.reward[-1] + self.gamma * max_last_q
        _, targets = jax.lax.scan(
            get_target,
            (lambda_returns, max_last_q),
            jax.tree.map(lambda x: x[:-1], trajectories),
            reverse=True,
        )
        targets = jnp.concatenate((targets, lambda_returns[None]))
        return targets

    def update(self, ts, minibatch):
        tr, ta = minibatch.trajectories, minibatch.targets

        def loss_fn(params):
            q_values = self.agent.apply(params, tr.obs, tr.action, method="take")
            return optax.l2_loss(q_values, ta).mean()

        grads = jax.grad(loss_fn)(ts.agent_ts.params)
        return ts.replace(agent_ts=ts.agent_ts.apply_gradients(grads=grads))