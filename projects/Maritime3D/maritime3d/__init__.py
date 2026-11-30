"""Maritime3D dataset, evaluation metric and shared config pieces.

Registered under mmdet3d's registries so that configs can refer to
`MaritimeDataset` / `MaritimeMetric` by name.
"""
from .centerformer_maritime import (MaritimeCenterFormer,
                                   SeaCenterFormerBboxHead)
from .evidence_centerpoint import (EvidenceAnchor,
                                   EvidenceCenterPointBBoxCoder,
                                   EvidenceSeaCenterHead,
                                   Pack3DDetInputsAnchor)
from .mari_fusion import (BEVFuseCenterPoint, MariFusionCenterPoint,
                          RaySplitFusionRefineHead)
from .row_fusion_centerpoint import (ROWFusionCenterPoint,
                                     ROWFusionRefineHead)
from .lcod_dataset import LCODDataset
from .lcod_sea_up import LoadSeaUpLCOD
from .lcod_metric import LCODMetric
from .maritime_dataset import MaritimeDataset
from .maritime_metric import MaritimeMetric
from .match_cost import NormalizedBBox3DL1Cost
from .pose_boxes import MaritimePoseBoxes
from .pose_centerpoint import (MaritimeCenterHead,
                               MaritimeClassBalancedGaussianFocalLoss,
                               MaritimePoseCenterPointBBoxCoder)
from .samplers import SequentialChunkSampler
from .sea_surface import SeaSurface
from .sea_up import SEA_HEAVE_META_KEYS, SEA_UP_META_KEYS, LoadSeaUp
from .sea_pose import EvidencePoseCenterPointBBoxCoder, EvidenceSeaPoseCenterHead
from .isfusion import (ISFusion, ISFusionEncoder, ISFusionHead,
                       ISFusionSECONDV2)
from .transfusion_lc import TransFusionLC, TransFusionLCHead
from .transforms import (MaritimeGlobalRotScaleTransImage,
                         ObjectAzimuthFilter)

__all__ = [
    'MaritimeCenterFormer', 'SeaCenterFormerBboxHead',
    'BEVFuseCenterPoint', 'MariFusionCenterPoint', 'RaySplitFusionRefineHead',
    'ROWFusionCenterPoint', 'ROWFusionRefineHead',
    'EvidenceAnchor', 'EvidenceCenterPointBBoxCoder', 'EvidenceSeaCenterHead',
    'Pack3DDetInputsAnchor', 'SeaSurface',
    'SequentialChunkSampler', 'LoadSeaUp', 'SEA_UP_META_KEYS', 'SEA_HEAVE_META_KEYS',
    'MaritimeDataset', 'MaritimeMetric', 'LCODDataset', 'LCODMetric',
    'LoadSeaUpLCOD',
    'ObjectAzimuthFilter',
    'MaritimeGlobalRotScaleTransImage', 'NormalizedBBox3DL1Cost',
    'MaritimePoseBoxes', 'MaritimeCenterHead',
    'MaritimeClassBalancedGaussianFocalLoss',
    'MaritimePoseCenterPointBBoxCoder', 'TransFusionLC', 'TransFusionLCHead',
    'ISFusion', 'ISFusionEncoder', 'ISFusionHead', 'ISFusionSECONDV2',
    'EvidenceSeaPoseCenterHead', 'EvidencePoseCenterPointBBoxCoder'
]
