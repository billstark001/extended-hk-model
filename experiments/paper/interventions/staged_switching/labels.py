"""Labels owned by this experiment protocol."""

LABELS = {'hold': 'Keep OpinionM9', 'switch': 'Switch to StructureM9', 'bridge': 'StructureM9 + bridge', 'hide_reposts': 'StructureM9 + hide reposts', 'early': 'Early', 'middle': 'Middle', 'late': 'Late'}


def label(name):
    return LABELS.get(name, name)
