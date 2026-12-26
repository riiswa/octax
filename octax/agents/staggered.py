"""Staggered resets: spread the time limits of the parallel environments."""
import jax


def init_staggered(algo, rng):
    """The initial train state of ``algo``, each environment's clock starting at a random point of the
    time limit: ``algo.train(train_state=init_staggered(algo, rng))``.

    Otherwise, in games that last until the time limit, all the environments reset together, and the
    agent only ever trains on one phase of the game at a time. The first episodes are shorter.
    """
    ts = algo.init_state(rng)
    time = ts.env_state.time
    time = jax.random.randint(
        jax.random.fold_in(rng, 1), time.shape, 0, algo.env_params.max_steps_in_episode, time.dtype
    )
    return ts.replace(env_state=ts.env_state.replace(time=time))
