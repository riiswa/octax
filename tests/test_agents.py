"""The PPO and PQN agents' convolutional feature extractor."""

import jax
import jax.numpy as jnp
import pytest

pytest.importorskip("rejax")

from octax.agents import PPOOctax, PQNOctax, init_staggered  # noqa: E402
from octax.environments import create_environment  # noqa: E402
from octax.wrappers import OctaxGymnaxWrapper, OctaxRejaxWrapper  # noqa: E402
from rejax.evaluate import evaluate  # noqa: E402


def convolution_kernel_shapes(agent_class):
    """The shapes of the agent's convolution kernels, in order."""
    env = OctaxRejaxWrapper(create_environment("brix")[0])
    params = env.default_params
    agent = agent_class.create_agent({}, env, params)
    obs = jnp.zeros((1, *env.observation_space(params).shape))
    extra = (jax.random.PRNGKey(1),) if agent_class is PPOOctax else ()
    variables = agent.init(jax.random.PRNGKey(0), obs, *extra)
    layers = variables["params"]["features"]
    names = sorted(layers, key=lambda name: int(name.split("_")[-1]))
    return [tuple(layers[name]["kernel"].shape) for name in names]


@pytest.mark.parametrize("agent_class", [PPOOctax, PQNOctax])
def test_convolutions_slide_over_the_screen_with_frames_as_channels(agent_class):
    """Each kernel is (height, width, in_channels, out_channels): the first
    reads the 4 stacked frames as its channels, and every convolution is
    two-dimensional. Before the fix, the first kernel read the screen's 64
    columns as channels, (8, 4, 64, 32), and the integer kernel sizes made
    the second and third one-dimensional, (4, 32, 64) and (3, 64, 64)."""
    assert convolution_kernel_shapes(agent_class) == [
        (8, 4, 4, 32),
        (4, 4, 32, 64),
        (3, 3, 64, 64),
    ]


@pytest.mark.parametrize("agent_class", [PPOOctax, PQNOctax])
def test_agents_train_and_evaluate(agent_class):
    """One training iteration and rejax's evaluation, on the installed gymnax."""
    env = OctaxRejaxWrapper(create_environment("brix")[0])
    params = env.default_params
    algo = agent_class(
        env=env, env_params=params, agent=agent_class.create_agent({}, env, params),
        eval_callback=lambda algo, ts, rng: evaluate(algo.make_act(ts), rng, env, params, 2, 5),
        num_envs=2, num_steps=4, num_minibatches=2, num_epochs=1, total_timesteps=8, eval_freq=8,
    )
    _, (lengths, returns) = jax.jit(algo.train)(jax.random.PRNGKey(0))
    assert lengths.shape == returns.shape == (2, 2)
    assert (lengths == 5).all()


def test_gymnax_wrapper_truncates_and_resets():
    """gymnax applies the time limit: truncated, not terminated, then a new episode."""
    env = OctaxGymnaxWrapper(create_environment("brix")[0])
    params = env.default_params.replace(max_steps_in_episode=2)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    ends = []
    for _ in range(2):
        _, state, _, terminated, truncated, _ = env.step(key, state, 0, params)
        ends.append((bool(terminated), bool(truncated)))
    assert ends == [(False, False), (False, True)]
    assert int(state.time) == 0


@pytest.mark.parametrize("agent_class", [PPOOctax, PQNOctax])
def test_seeds_under_vmap_learn_as_they_do_alone(agent_class):
    env = OctaxRejaxWrapper(create_environment("brix")[0])
    params = env.default_params
    algo = agent_class(
        env=env, env_params=params, agent=agent_class.create_agent({}, env, params),
        eval_callback=lambda *_: None,
        num_envs=2, num_steps=4, num_minibatches=1, num_epochs=1, total_timesteps=8, eval_freq=8,
    )
    states = jax.vmap(algo.init_state)(jax.random.split(jax.random.PRNGKey(0), 2))
    together = jax.jit(jax.vmap(algo.train_iteration))(states).agent_ts.params
    for i in range(2):
        alone = jax.jit(algo.train_iteration)(jax.tree.map(lambda x: x[i], states)).agent_ts.params
        for x, y in zip(jax.tree.leaves(together), jax.tree.leaves(alone)):
            assert jnp.allclose(x[i], y, atol=1e-4)


@pytest.mark.parametrize("agent_class", [PPOOctax, PQNOctax])
def test_staggered_resets_only_change_the_clocks(agent_class):
    env = OctaxRejaxWrapper(create_environment("brix")[0])
    params = env.default_params
    algo = agent_class(
        env=env, env_params=params, agent=agent_class.create_agent({}, env, params),
        eval_callback=lambda algo, ts, rng: evaluate(algo.make_act(ts), rng, env, params, 2, 5),
        num_envs=64, num_steps=4, num_minibatches=2, num_epochs=1, total_timesteps=256, eval_freq=256,
    )
    rng = jax.random.PRNGKey(0)
    ts, plain = init_staggered(algo, rng), algo.init_state(rng)
    time = ts.env_state.time
    assert (time >= 0).all() and (time < 4500).all() and time.std() > 1000
    unstaggered = ts.replace(env_state=ts.env_state.replace(time=plain.env_state.time))
    leaves, plain_leaves = jax.tree.leaves(unstaggered), jax.tree.leaves(plain)
    assert len(leaves) == len(plain_leaves)
    assert all(jnp.array_equal(x, y) for x, y in zip(leaves, plain_leaves))
    ts, _ = jax.jit(lambda: algo.train(train_state=init_staggered(algo, rng)))()
    assert ts.env_state.time.std() > 1000
