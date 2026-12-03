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
]
