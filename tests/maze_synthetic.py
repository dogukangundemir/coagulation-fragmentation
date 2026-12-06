"""Shared helpers: small synthetic lattice mazes in the curriculum format.

Offline stand-in for the Hugging Face curriculum rows: a perfect maze from a
deterministic recursive backtracker on an n x n lattice, rendered as the
dataset's ASCII format ('#' wall, 'S' start, 'E' goal, space = free), plus a
provided solution string of moves (N/S/E/W, 2 ASCII cells per move).

The solution is known by construction (spec R6: no search anywhere, tests
included): the backtracker carves a spanning tree, and in a perfect maze the
unique wall-free route from the root S=(1,1) to any cell is exactly the
tree route recorded while carving. No solver of any kind is run.
"""
import numpy as np

DELTAS = {"N": (-2, 0), "S": (2, 0), "E": (0, 2), "W": (0, -2)}
MOVE_OF = {delta: mv for mv, delta in DELTAS.items()}


def make_maze_grid(rng, n=5, with_tree=False):
    """Perfect maze (spanning tree, no braids) as a (2n+1, 2n+1) wall grid.

    With with_tree=True also return the carving parent map
    par: cell -> (parent cell, move), rooted at S=(1,1): the carved maze is
    the spanning tree, so par gives the maze's unique S->cell route for
    every cell without any search.
    """
    size = 2 * n + 1
    grid = np.ones((size, size), np.int8)
    par = {(1, 1): None}
    visited = np.zeros((n, n), bool)
    visited[0, 0] = True
    grid[1, 1] = 0
    stack = [(0, 0)]
    while stack:
        i, j = stack[-1]
        cand = [(i + di, j + dj) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= i + di < n and 0 <= j + dj < n and not visited[i + di, j + dj]]
        if cand:
            ni, nj = cand[int(rng.integers(len(cand)))]
            grid[2 * ni + 1, 2 * nj + 1] = 0
            grid[i + ni + 1, j + nj + 1] = 0
            visited[ni, nj] = True
            par[(2 * ni + 1, 2 * nj + 1)] = \
                ((2 * i + 1, 2 * j + 1), MOVE_OF[(2 * (ni - i), 2 * (nj - j))])
            stack.append((ni, nj))
        else:
            stack.pop()
    return (grid, par) if with_tree else grid


def moves_to(goal, par):
    """Move string of the carved tree route from the root S to `goal`."""
    path, cur = [], goal
    while par[cur] is not None:
        prev, mv = par[cur]
        path.append(mv)
        cur = prev
    return "".join(reversed(path))


def make_ascii(grid, start, goal):
    lines = []
    for r in range(grid.shape[0]):
        row = ""
        for c in range(grid.shape[1]):
            if grid[r, c]:
                row += "#"
            elif (r, c) == start:
                row += "S"
            elif (r, c) == goal:
                row += "E"
            else:
                row += " "
        lines.append(row)
    return "\n".join(lines)


def make_example(rng, n=5, min_moves=4):
    """(ascii, solution) pair in the curriculum format: S=(1,1) to a far E."""
    grid, par = make_maze_grid(rng, n, with_tree=True)
    start = (1, 1)
    lattice = [(2 * i + 1, 2 * j + 1) for i in range(n) for j in range(n)]
    goals = [g for g in lattice if len(moves_to(g, par)) >= min_moves]
    goal = goals[int(rng.integers(len(goals)))]
    return make_ascii(grid, start, goal), moves_to(goal, par)


def make_batch(seed=0, count=8, n=5, min_moves=4):
    """Several (ascii, solution) examples for MazeDataset-style use."""
    rng = np.random.default_rng(seed)
    return [make_example(rng, n=n, min_moves=min_moves) for _ in range(count)]
