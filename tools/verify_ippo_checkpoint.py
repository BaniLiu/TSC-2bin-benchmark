"""Load all IPPO T1 checkpoints and verify finite 11-action actor weights."""
import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--episode', type=int, required=True)
    args = parser.parse_args()
    summaries = []
    for rank in range(16):
        path = args.model_dir / f'{args.episode}_{rank}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if not state or not all(torch.isfinite(value).all() for value in state.values()):
            raise AssertionError(f'Nonfinite or empty checkpoint: {path}')
        head = state['5.child_modules.0.0.weight']
        if tuple(head.shape) != (11, 64):
            raise AssertionError(f'Actor head shape {tuple(head.shape)} in {path}')
        summaries.append({'rank': rank, 'actor_head': list(head.shape), 'file': str(path)})
    print(json.dumps({'loaded': len(summaries), 'checkpoints': summaries}, indent=2))


if __name__ == '__main__':
    main()
