"""`pip install octax`, without extras, is enough to play."""
import subprocess
import sys


def test_plays_without_the_extras():
    code = """
import sys
for name in ("cv2", "PIL", "pygame", "gymnax", "rejax", "optax"):
    sys.modules[name] = None  # importing it now fails
import jax
import octax
from octax.environments import create_environment
env, _ = create_environment("brix", render_mode="rgb_array")
state, _, _ = env.reset(jax.random.PRNGKey(0))
state, *_ = env.step(state, 0)
assert env.render(state).ndim == 3
"""
    subprocess.run([sys.executable, "-c", code], check=True)
