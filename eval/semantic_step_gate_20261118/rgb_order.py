"""Explicit row slots for the separately named RGB reorder command protocol."""

DIRECTIONAL = 'reorder_rgb_directional_v1'
RGB = 'blocks_ranking_rgb'
ORDER = ('block3', 'block2', 'block1')
COLOURS = {'block1': 'red', 'block2': 'green', 'block3': 'blue'}


def directional_steps(steps):
    """Keep every action/hand unchanged; disambiguate the three placement captions."""
    result = []
    placed = []
    for step in steps:
        places = [frame for frame in step['frames'] if frame['verb'] == 'place']
        if not places:
            result.append(step)
            continue
        if len(step['frames']) != 1:
            raise ValueError('Expected one placement and no simultaneous action')
        obj, arm = places[0]['obj'], places[0]['arm']
        if len(placed) >= len(ORDER) or obj != ORDER[len(placed)] or arm not in ('left', 'right'):
            raise ValueError(f'Unexpected RGB reorder placement {places[0]}')
        if not placed:
            destination = 'at the left end of a horizontal row'
        else:
            previous = COLOURS[placed[-1]]
            destination = f'immediately to the right of the {previous} block in the same row'
        caption = f'place the {COLOURS[obj]} block {destination} with the {arm} arm'
        result.append(dict(step, caption=caption))
        placed.append(obj)
    if tuple(placed) != ORDER:
        raise ValueError(f'Incomplete RGB placement sequence: {placed}')
    return result
