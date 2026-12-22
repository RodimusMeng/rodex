"""Pinned diagnostic feature parameters for measured source preparation."""
from types import SimpleNamespace as NS


def filter_config():
    return NS(contact=.015, edge_frames=5,
        obj_offdisk_untouched=NS(frames=5, max_height=.15),
        wrist_acc_spike=NS(max_acc=60., smooth=3),
        obj_below_desk=NS(min_z=-.05), too_short=NS(min_sec=2.5),
        first_unsupported=NS(base_band=.01, slack=.005))
