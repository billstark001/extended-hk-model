"""Study encodings; typography and figure sizing remain common.plotting-owned."""

CHANNELS = ("U", "O", "P")
CHANNEL_COLORS = {"U": "#4d4d4d", "O": "#0072B2", "P": "#D55E00", "S": "#009E73"}
POLICIES = ("OpinionM9", "StructureM9")
P_VALUES = (0., .1, .25, .5)
EVENT_HATCHES = {"loss_intensity": "", "regeneration_intensity": "///"}
METRIC_LABELS = {
    "mean_count": "Mean compatible holders",
    "loss_intensity": "Loss / 1,000 active holder-rounds",
    "regeneration_intensity": "Regeneration / 1,000 seen-inactive holder-rounds",
    "rmst": "Restricted continuous duration (rounds)",
}
