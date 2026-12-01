"""Labels owned by this experiment protocol."""

LABELS = {'hold': 'Keep OpinionM9', 'always_structure': 'Always StructureM9', 'state': 'State trigger', 'fixed': 'Fixed step'}


def label(name):
    return LABELS.get(name, name)
