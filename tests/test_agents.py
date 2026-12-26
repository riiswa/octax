"""The PPO and PQN agents' convolutional feature extractor."""

import jax
import jax.numpy as jnp
import pytest

pytest.importorskip("rejax")

from octax.agents import PPOOctax, PQNOctax  # noqa: E402
from octax.environments import create_environment  # noqa: E402
from octax.wrappers import OctaxGymnaxWrapper  # noqa: E402


def convolution_kernel_shapes(agent_class):
    """The shapes of the agent's convolution kernels, in order."""
    env = OctaxGymnaxWrapper(create_environment("brix")[0])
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
