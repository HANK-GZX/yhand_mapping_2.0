"""Fixed WCH adapter layout used by the three-channel collector."""

CHANNELS = (
    ("CH3", "proximal", "/dev/ttyCH9344USB2"),
    ("CH2", "middle", "/dev/ttyCH9344USB1"),
    ("CH1", "distal", "/dev/ttyCH9344USB0"),
)
