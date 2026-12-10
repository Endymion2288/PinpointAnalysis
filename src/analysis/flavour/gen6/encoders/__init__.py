"""Pinpoint-Gen6 sub-detector encoders package (Engine 0 + Calorimeter + Spectrometer)."""

from __future__ import annotations

from analysis.flavour.gen6.encoders.calorimeter import (
    CalMicroTopologyPredictor,
    CleanDAMPEDesat,
    MaskedRMSNorm2D,
    MaskedRMSNormStereoNexus,
    MaskedStereoCalEncoder,
    TransportHydraCalEncoder,
)
from analysis.flavour.gen6.encoders.silicon import (
    BremMoliereKalmanNet,
    CleanDualSiEncoder,
    CoincidencePTv3Encoder,
    MaskFormerTrackVtxDecoder,
)
from analysis.flavour.gen6.encoders.silicon_fullpix import (
    IPTSpecCollimator,
    NDIVEBilloirV2,
    PAFlatFormerBackbone,
    PinpointEDmambaGate,
    PinpointFullPixFrontend,
    RayShearedFovealDeepCore,
    SmartPixStampNet,
    TripletKinkGNN,
)
from analysis.flavour.gen6.encoders.calorimeter_gen7 import (
    Gen7CalorimeterEncoder,
    Gen7DAMPEDesat,
    Gen7Sparse2DBarSubShowerBackbone,
)
from analysis.flavour.gen6.encoders.silicon_gen7 import (
    FastExitIPTIntermEncoder,
    Gen7BilloirNDIVE,
    Gen7PTv3Backbone,
    Gen7SmartPixStampNet,
    Gen7VertexSiFrontend,
    compute_gen7_hungarian_track_slot_loss,
)
from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder

__all__ = [
    # Priority-#1 Engine 0 (Full-Pixel Silicon)
    "PinpointEDmambaGate",
    "SmartPixStampNet",
    "PAFlatFormerBackbone",
    "RayShearedFovealDeepCore",
    "TripletKinkGNN",
    "NDIVEBilloirV2",
    "IPTSpecCollimator",
    "PinpointFullPixFrontend",
    # Centroid Control & Beyond-1 KalmanNet
    "CleanDualSiEncoder",
    "CoincidencePTv3Encoder",
    "MaskFormerTrackVtxDecoder",
    "BremMoliereKalmanNet",
    # Calorimeter Encoders
    "MaskedRMSNorm2D",
    "CleanDAMPEDesat",
    "MaskedRMSNormStereoNexus",
    "TransportHydraCalEncoder",
    "CalMicroTopologyPredictor",
    "MaskedStereoCalEncoder",
    # Spectrometer Encoder
    "CleanSmearedSpectrometerEncoder",
    # Gen7 Split-Path Silicon & Sparse 2D Calorimeter
    "FastExitIPTIntermEncoder",
    "Gen7SmartPixStampNet",
    "Gen7PTv3Backbone",
    "Gen7BilloirNDIVE",
    "Gen7VertexSiFrontend",
    "compute_gen7_hungarian_track_slot_loss",
    "Gen7DAMPEDesat",
    "Gen7Sparse2DBarSubShowerBackbone",
    "Gen7CalorimeterEncoder",
]
