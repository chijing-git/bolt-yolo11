# YOLO11 Model Zoo — 完整模型配置文件清单

> 自动生成于 2026-05-25 | 来源: `ultralytics-yolo11-main/ultralytics/cfg/models/11/`

## 统计概览

| 类别 | 数量 |
|------|------|
| 检测模型 (根目录 .yaml) | 434 |
| 分割模型 (seg_novel/ .yaml) | 22 |
| **总计** | **456** |

---

## 一、检测模型 (Detect) — `cfg/models/11/*.yaml`

### 1.1 Backbone 替换 / 特征提取骨干 (Backbone Variants)
| # | 文件名 | 说明 |
|---|--------|------|
| 1 | `yolo11-convnextv2.yaml` | ConvNeXt V2 骨干 |
| 2 | `yolo11-efficientViT.yaml` | EfficientViT 骨干 |
| 3 | `yolo11-fasternet.yaml` | FasterNet 骨干 |
| 4 | `yolo11-inceptionnext.yaml` | InceptionNeXt 骨干 |
| 5 | `yolo11-lsnet.yaml` | LSNet 骨干 |
| 6 | `yolo11-mambaout.yaml` | MambaOut 骨干 |
| 7 | `yolo11-mobilenetv4.yaml` | MobileNetV4 骨干 |
| 8 | `yolo11-overlock.yaml` | Overlock 骨干 |
| 9 | `yolo11-pkinet.yaml` | PKINet 骨干 |
| 10 | `yolo11-repvit.yaml` | RepViT 骨干 |
| 11 | `yolo11-rmt.yaml` | RMT 骨干 |
| 12 | `yolo11-starnet.yaml` | StarNet 骨干 |
| 13 | `yolo11-swintransformer.yaml` | Swin Transformer 骨干 |
| 14 | `yolo11-timm.yaml` | timm 库通用骨干 |
| 15 | `yolo11-unireplknet.yaml` | UniRepLKNet 骨干 |
| 16 | `yolo11-vanillanet.yaml` | VanillaNet 骨干 |
| 17 | `yolo11-RepHGNetV2.yaml` | RepHGNetV2 |
| 18 | `yolo11-HGNetV2.yaml` | HGNetV2 |
| 19 | `yolo11-GhostHGNetV2.yaml` | GhostHGNetV2 |
| 20 | `yolo11-DynamicHGNetV2.yaml` | DynamicHGNetV2 |
| 21 | `yolo11-RevCol.yaml` | RevCol (可逆列网络) |
| 22 | `yolo11-CSwinTransformer.yaml` | CSwin Transformer |
| 23 | `yolo11-CTrans.yaml` | CTrans |
| 24 | `yolo11-EfficientFormerV2.yaml` | EfficientFormerV2 |
| 25 | `yolo11-FocalModulation.yaml` | Focal Modulation |
| 26 | `yolo11-TransNeXt.yaml` | TransNeXt |

### 1.2 RepStem / Stem 替换
| # | 文件名 | 说明 |
|---|--------|------|
| 27 | `yolo11-LoGStem.yaml` | LoGStem (Laplacian of Gaussian) |
| 28 | `yolo11-EIEStem.yaml` | EIEStem |
| 29 | `yolo11-RepStem.yaml` | RepStem |

### 1.3 检测头 (Head) 变体
| # | 文件名 | 说明 |
|---|--------|------|
| 30 | `yolo11-EfficientHead.yaml` | EfficientHead |
| 31 | `yolo11-SEAMHead.yaml` | SEAMHead (特征对齐检测头) |
| 32 | `yolo11-MultiSEAMHead.yaml` | MultiSEAMHead |
| 33 | `yolo11-LQEHead.yaml` | LQEHead (局部质量增强头) |
| 34 | `yolo11-dyhead.yaml` | DyHead (动态检测头) |
| 35 | `yolo11-dyhead-DCNV3.yaml` | DyHead + DCNv3 |
| 36 | `yolo11-dyhead-DCNV4.yaml` | DyHead + DCNv4 |

### 1.4 Neck / FPN 变体 (特征融合)
| # | 文件名 | 说明 |
|---|--------|------|
| 37 | `yolo11-ADown.yaml` | ADown 下采样 |
| 38 | `yolo11-AFPN-P345.yaml` | AFPN (P3-P5) |
| 39 | `yolo11-AFPN-P345-Custom.yaml` | AFPN Custom |
| 40 | `yolo11-AFPN-P2345.yaml` | AFPN (P2-P5) |
| 41 | `yolo11-AFPN-P2345-Custom.yaml` | AFPN Custom P2-P5 |
| 42 | `yolo11-AIFI.yaml` | AIFI (自适应实例特征交互) |
| 43 | `yolo11-AIFIRepBN.yaml` | AIFI + RepBN |
| 44 | `yolo11-ASF.yaml` | ASF (自适应空间融合) |
| 45 | `yolo11-ASF-P2.yaml` | ASF + P2 |
| 46 | `yolo11-ASF-DySample.yaml` | ASF + DySample |
| 47 | `yolo11-ASSR.yaml` | ASSR |
| 48 | `yolo11-AggregatedAttention.yaml` | 聚合注意力 |
| 49 | `yolo11-attention.yaml` | 注意力增强 Neck |
| 50 | `yolo11-atthead.yaml` | Attention Head |
| 51 | `yolo11-aux.yaml` | 辅助检测头 |
| 52 | `yolo11-bifpn.yaml` | BiFPN |
| 53 | `yolo11-bifpn-GLSA.yaml` | BiFPN + GLSA |
| 54 | `yolo11-bifpn-SDI.yaml` | BiFPN + SDI |
| 55 | `yolo11-BIMAFPN.yaml` | BIMAFPN |
| 56 | `yolo11-CAFM.yaml` | CAFM |
| 57 | `yolo11-CAFMFusion.yaml` | CAFMFusion |
| 58 | `yolo11-CARAFE.yaml` | CARAFE 上采样 |
| 59 | `yolo11-CDFA.yaml` | CDFA |
| 60 | `yolo11-CGAFusion.yaml` | CGAFusion |
| 61 | `yolo11-CGRFPN.yaml` | CGRFPN |
| 62 | `yolo11-CSFCN.yaml` | CSFCN |
| 63 | `yolo11-CSMHSA.yaml` | CSMHSA |
| 64 | `yolo11-CSP-EDLAN.yaml` | CSP-EDLAN |
| 65 | `yolo11-CSP-FreqSpatial.yaml` | CSP-FreqSpatial |
| 66 | `yolo11-CSP-PMSFA.yaml` | CSP-PMSFA |
| 67 | `yolo11-CSP-PTB.yaml` | CSP-PTB |
| 68 | `yolo11-ContextGuideFPN.yaml` | 上下文引导 FPN |
| 69 | `yolo11-ContextGuidedDown.yaml` | 上下文引导下采样 |
| 70 | `yolo11-Converse2D.yaml` | Converse2D |
| 71 | `yolo11-DBBNCSPELAN.yaml` | DBB + NCSPELAN |
| 72 | `yolo11-DGCST.yaml` | DGCST |
| 73 | `yolo11-DPCF.yaml` | DPCF |
| 74 | `yolo11-DRBNCSPELAN.yaml` | DRB + NCSPELAN |
| 75 | `yolo11-dysample.yaml` | DySample 动态上采样 |
| 76 | `yolo11-EMBSFPN.yaml` | EMBSFPN |
| 77 | `yolo11-EMBSFPN-SC.yaml` | EMBSFPN + SC |
| 78 | `yolo11-ERM.yaml` | ERM |
| 79 | `yolo11-ESMoE.yaml` | ESMoE (专家混合) |
| 80 | `yolo11-ETB.yaml` | ETB |
| 81 | `yolo11-EUCB.yaml` | EUCB |
| 82 | `yolo11-EUCB-SC.yaml` | EUCB + SC |
| 83 | `yolo11-EfficientRepBiPAN.yaml` | EfficientRepBiPAN (Gold-YOLO 风格) |
| 84 | `yolo11-FAAFusion.yaml` | FAAFusion |
| 85 | `yolo11-FAENet.yaml` | FAENet |
| 86 | `yolo11-FCM.yaml` | FCM |
| 87 | `yolo11-FDPN.yaml` | FDPN |
| 88 | `yolo11-FDPN-DASI.yaml` | FDPN + DASI |
| 89 | `yolo11-FDPN-TADDH.yaml` | FDPN + TADDH |
| 90 | `yolo11-FeaturePyramidSharedConv.yaml` | 共享卷积特征金字塔 |
| 91 | `yolo11-FreqFFPN.yaml` | 频域 FFPN |
| 92 | `yolo11-FSConv.yaml` | FSConv |
| 93 | `yolo11-GDFPN.yaml` | GDFPN |
| 94 | `yolo11-GDSAFusion.yaml` | GDSAFusion |
| 95 | `yolo11-GFPN.yaml` | GFPN |
| 96 | `yolo11-GLSA.yaml` | GLSA |
| 97 | `yolo11-GlobalEdgeInformationTransfer1.yaml` | 全局边缘信息传递 v1 |
| 98 | `yolo11-GlobalEdgeInformationTransfer2.yaml` | 全局边缘信息传递 v2 |
| 99 | `yolo11-GlobalEdgeInformationTransfer3.yaml` | 全局边缘信息传递 v3 |
| 100 | `yolo11-goldyolo.yaml` | Gold-YOLO |
| 101 | `yolo11-goldyolo-asf.yaml` | Gold-YOLO + ASF |
| 102 | `yolo11-fasternet-bifpn.yaml` | FasterNet + BiFPN |
| 103 | `yolo11-HAFB-1.yaml` | HAFB v1 |
| 104 | `yolo11-HAFB-2.yaml` | HAFB v2 |
| 105 | `yolo11-HFFE.yaml` | HFFE |
| 106 | `yolo11-HS-FPN.yaml` | HS-FPN |
| 107 | `yolo11-HSFPN.yaml` | HSFPN |
| 108 | `yolo11-HSPAN.yaml` | HSPAN |
| 109 | `yolo11-HSPAN-DySample.yaml` | HSPAN + DySample |
| 110 | `yolo11-HWD.yaml` | HWD |
| 111 | `yolo11-hyper.yaml` | Hyper |
| 112 | `yolo11-hyper-MFM.yaml` | Hyper + MFM |
| 113 | `yolo11-LAWDS.yaml` | LAWDS |
| 114 | `yolo11-MAFPN.yaml` | MAFPN |
| 115 | `yolo11-MBSMFFPN.yaml` | MBSMFFPN |
| 116 | `yolo11-MFM.yaml` | MFM |
| 117 | `yolo11-MFMMAFPN.yaml` | MFM + MAFPN |
| 118 | `yolo11-MFPM.yaml` | MFPM |
| 119 | `yolo11-MSAM.yaml` | MSAM |
| 120 | `yolo11-MutilBackbone-DAF.yaml` | 多骨干 + DAF |
| 121 | `yolo11-MutilBackbone-HAFB.yaml` | 多骨干 + HAFB |
| 122 | `yolo11-MutilBackbone-MSGA.yaml` | 多骨干 + MSGA |
| 123 | `yolo11-NSFPN.yaml` | NSFPN |
| 124 | `yolo11-OREPANCSPELAN.yaml` | OREPA + NCSPELAN |
| 125 | `yolo11-PGI.yaml` | PGI (Programmable Gradient Information) |
| 126 | `yolo11-PSFM.yaml` | PSFM |
| 127 | `yolo11-PST.yaml` | PST |
| 128 | `yolo11-RCSOSA.yaml` | RCSOSA |
| 129 | `yolo11-RFPN.yaml` | RFPN |
| 130 | `yolo11-RGCSPELAN.yaml` | RGCSPELAN |
| 131 | `yolo11-ReCalibrationFPN-P345.yaml` | 重新校准 FPN (P3-P5) |
| 132 | `yolo11-ReCalibrationFPN-P3456.yaml` | 重新校准 FPN (P3-P6) |
| 133 | `yolo11-ReCalibrationFPN-P2345.yaml` | 重新校准 FPN (P2-P5) |
| 134 | `yolo11-RepHMS.yaml` | RepHMS |
| 135 | `yolo11-RepNCSPELAN.yaml` | RepNCSPELAN |
| 136 | `yolo11-RepNCSPELAN_CAA.yaml` | RepNCSPELAN + CAA |
| 137 | `yolo11-SDI.yaml` | SDI |
| 138 | `yolo11-SDFM.yaml` | SDFM |
| 139 | `yolo11-slimneck.yaml` | SlimNeck (GSConv/VoVGSCSP) |
| 140 | `yolo11-slimneck-WFU.yaml` | SlimNeck + WFU |
| 141 | `yolo11-SOEP.yaml` | SOEP |
| 142 | `yolo11-SOEP-MFM.yaml` | SOEP + MFM |
| 143 | `yolo11-SOEP-PST.yaml` | SOEP + PST |
| 144 | `yolo11-SOEP-RFPN.yaml` | SOEP + RFPN |
| 145 | `yolo11-SOEP-RFPN-MFM.yaml` | SOEP + RFPN + MFM |
| 146 | `yolo11-SPDConv.yaml` | SPDConv |
| 147 | `yolo11-SPPF-LSKA.yaml` | SPPF + LSKA (大核空间注意力) |
| 148 | `yolo11-SRFD.yaml` | SRFD |
| 149 | `yolo11-TADDH.yaml` | TADDH (任务感知动态检测头) |
| 150 | `yolo11-WFU.yaml` | WFU (加权特征融合) |
| 151 | `yolo11-WaveletPool.yaml` | 小波池化 |

### 1.5 C2PSA / PSA 注意力模块变体 (拼接到 Neck)
| # | 文件名 | 说明 |
|---|--------|------|
| 152 | `yolo11-C2PSA-CGLU.yaml` | PSA + CGLU |
| 153 | `yolo11-C2PSA-DML.yaml` | PSA + DML (深度互学习) |
| 154 | `yolo11-C2PSA-DYT.yaml` | PSA + DYT |
| 155 | `yolo11-C2PSA-EDFFN.yaml` | PSA + EDFFN |
| 156 | `yolo11-C2PSA-EGSA.yaml` | PSA + EGSA (增强全局空间注意力) |
| 157 | `yolo11-C2PSA-EPGO.yaml` | PSA + EPGO |
| 158 | `yolo11-C2PSA-FMFFN.yaml` | PSA + FMFFN |
| 159 | `yolo11-C2PSA-LRSA.yaml` | PSA + LRSA |
| 160 | `yolo11-C2PSA-MALA.yaml` | PSA + MALA |
| 161 | `yolo11-C2PSA-Mona.yaml` | PSA + Mona |
| 162 | `yolo11-C2PSA-SEFFN.yaml` | PSA + SEFFN (压缩激励前馈) |
| 163 | `yolo11-C2PSA-SEFN.yaml` | PSA + SEFN |
| 164 | `yolo11-C2PSA-SWSA.yaml` | PSA + SWSA (滑动窗口自注意力) |

### 1.6 C2 通用模块变体 (卷积模块)
| # | 文件名 | 说明 |
|---|--------|------|
| 165 | `yolo11-C2ASSA.yaml` | C2 + ASSA |
| 166 | `yolo11-C2BinaryAttn.yaml` | C2 + 二值注意力 |
| 167 | `yolo11-C2BRA.yaml` | C2 + BRA (双向残差注意力) |
| 168 | `yolo11-C2CGA.yaml` | C2 + CGA (通道分组注意力) |
| 169 | `yolo11-C2CGTA.yaml` | C2 + CGTA |
| 170 | `yolo11-C2DA.yaml` | C2 + DA (可变形注意力) |
| 171 | `yolo11-C2DPB.yaml` | C2 + DPB |
| 172 | `yolo11-C2DWMMSA.yaml` | C2 + DWMMSA (深度可分离多尺度多头自注意力) |
| 173 | `yolo11-C2LCGA.yaml` | C2 + LCGA |
| 174 | `yolo11-C2MSLA.yaml` | C2 + MSLA |
| 175 | `yolo11-C2Pola.yaml` | C2 + Pola |
| 176 | `yolo11-C2Pola-DYT.yaml` | C2 + Pola + DYT |
| 177 | `yolo11-C2TSSA.yaml` | C2 + TSSA |
| 178 | `yolo11-C2TSSA-DYT.yaml` | C2 + TSSA + DYT |
| 179 | `yolo11-C2TSSA-DYT-Mona.yaml` | C2 + TSSA + DYT + Mona |
| 180 | `yolo11-C2TSSA-DYT-Mona-EDFFN.yaml` | C2 + TSSA + DYT + Mona + EDFFN |
| 181 | `yolo11-C2TSSA-DYT-Mona-SEFFN.yaml` | C2 + TSSA + DYT + Mona + SEFFN |
| 182 | `yolo11-C2TSSA-DYT-Mona-SEFN.yaml` | C2 + TSSA + DYT + Mona + SEFN |
| 183 | `yolo11-C2WCA.yaml` | C2 + WCA (加权通道注意力) |

### 1.7 C3k2 模块替换 (Bottleneck 组件) — 核心改进区

#### 1.7.1 轻量卷积 / 高效设计
| # | 文件名 | 说明 |
|---|--------|------|
| 184 | `yolo11-C3k2-PConv.yaml` | PConv (部分卷积) |
| 185 | `yolo11-C3k2-gConv.yaml` | gConv (分组卷积) |
| 186 | `yolo11-C3k2-wConv.yaml` | wConv (加权卷积) |
| 187 | `yolo11-C3k2-AP.yaml` | AP (平均池化) |

#### 1.7.2 动态卷积 / 可变形卷积
| # | 文件名 | 说明 |
|---|--------|------|
| 188 | `yolo11-C3k2-AKConv.yaml` | AKConv (自适应核卷积) |
| 189 | `yolo11-C3k2-DCNV2.yaml` | DCNv2 |
| 190 | `yolo11-C3k2-DCNV2-Dynamic.yaml` | DCNv2 + Dynamic |
| 191 | `yolo11-C3k2-DCNV3.yaml` | DCNv3 |
| 192 | `yolo11-C3k2-DCNV4.yaml` | DCNv4 |
| 193 | `yolo11-C3k2-DEConv.yaml` | DEConv |
| 194 | `yolo11-C3k2-DEGConv.yaml` | DEGConv |
| 195 | `yolo11-C3k2-DynamicConv.yaml` | 动态卷积 |
| 196 | `yolo11-C3k2-DynamicFilter.yaml` | 动态滤波器 |
| 197 | `yolo11-C3k2-DySnakeConv.yaml` | DySnakeConv (动态蛇形卷积) |
| 198 | `yolo11-C3k2-DWR.yaml` | DWR |
| 199 | `yolo11-C3k2-DWR-DRB.yaml` | DWR + DRB |
| 200 | `yolo11-C3k2-ODConv.yaml` | ODConv (全维动态卷积) |
| 201 | `yolo11-C3k2-PFDConv.yaml` | PFDConv |
| 202 | `yolo11-C3k2-PSFSConv.yaml` | PSFSConv |
| 203 | `yolo11-C3k2-SFSConv.yaml` | SFSConv |
| 204 | `yolo11-C3k2-SCConv.yaml` | SCConv |
| 205 | `yolo11-C3k2-SCcConv.yaml` | SCcConv |
| 206 | `yolo11-C3k2-WTConv.yaml` | WTConv (小波变换卷积) |
| 207 | `yolo11-C3k2-IDWB.yaml` | IDWB |
| 208 | `yolo11-C3k2-IDWC.yaml` | IDWC |

#### 1.7.3 注意力机制系列
| # | 文件名 | 说明 |
|---|--------|------|
| 209 | `yolo11-C3k2-AdditiveBlock.yaml` | AdditiveBlock |
| 210 | `yolo11-C3k2-AdditiveBlock-CGLU.yaml` | AdditiveBlock + CGLU |
| 211 | `yolo11-C3k2-AggregatedAtt.yaml` | 聚合注意力 |
| 212 | `yolo11-C3k2-CaFormer.yaml` | CaFormer |
| 213 | `yolo11-C3k2-CaFormer-CGLU.yaml` | CaFormer + CGLU |
| 214 | `yolo11-C3k2-CAMixer.yaml` | CAMixer (通道-空间混合器) |
| 215 | `yolo11-C3k2-CFBlock.yaml` | CFBlock |
| 216 | `yolo11-C3k2-CloAtt.yaml` | CloAtt (闭式注意力) |
| 217 | `yolo11-C3k2-CNCM.yaml` | CNCM |
| 218 | `yolo11-C3k2-ContextGuided.yaml` | 上下文引导 |
| 219 | `yolo11-C3k2-ConvAttn.yaml` | 卷积注意力 |
| 220 | `yolo11-C3k2-Converse.yaml` | Converse |
| 221 | `yolo11-C3k2-ConverseB.yaml` | ConverseB |
| 222 | `yolo11-C3k2-ConvFormer.yaml` | ConvFormer |
| 223 | `yolo11-C3k2-ConvFormer-CGLU.yaml` | ConvFormer + CGLU |
| 224 | `yolo11-C3k2-CSI.yaml` | CSI |
| 225 | `yolo11-C3k2-CSSC.yaml` | CSSC |
| 226 | `yolo11-C3k2-CTA.yaml` | CTA (通道-时间注意力) |
| 227 | `yolo11-C3k2-DAttention.yaml` | DAttention |
| 228 | `yolo11-C3k2-DLKA.yaml` | DLKA (可变形大核注意力) |
| 229 | `yolo11-C3k2-DSA.yaml` | DSA (可变形空间注意力) |
| 230 | `yolo11-C3k2-DSAN.yaml` | DSAN |
| 231 | `yolo11-C3k2-DSAN-EDFFN.yaml` | DSAN + EDFFN |
| 232 | `yolo11-C3k2-EMA.yaml` | EMA (高效多尺度注意力) |
| 233 | `yolo11-C3k2-EMBC.yaml` | EMBC |
| 234 | `yolo11-C3k2-EMSC.yaml` | EMSC |
| 235 | `yolo11-C3k2-EMSCP.yaml` | EMSCP |
| 236 | `yolo11-C3k2-ESC.yaml` | ESC |
| 237 | `yolo11-C3k2-EVA.yaml` | EVA |
| 238 | `yolo11-C3k2-EVS.yaml` | EVS |
| 239 | `yolo11-C3k2-FocusedLinearAttention.yaml` | 聚焦线性注意力 |
| 240 | `yolo11-C3k2-GLGM.yaml` | GLGM |
| 241 | `yolo11-C3k2-HDRAB.yaml` | HDRAB |
| 242 | `yolo11-C3k2-Heat.yaml` | Heat (热力图注意力) |
| 243 | `yolo11-C3k2-LGLB.yaml` | LGLB |
| 244 | `yolo11-C3k2-LSBlock.yaml` | LSBlock |
| 245 | `yolo11-C3k2-LWGA.yaml` | LWGA |
| 246 | `yolo11-C3k2-MFEB.yaml` | MFEB |
| 247 | `yolo11-C3k2-MLCA.yaml` | MLCA (多尺度大卷积注意力) |
| 248 | `yolo11-C3k2-MSB.yaml` | MSB (多尺度块) |
| 249 | `yolo11-C3k2-MSInit.yaml` | MSInit |
| 250 | `yolo11-C3k2-MSM.yaml` | MSM |
| 251 | `yolo11-C3k2-MSMHSA-CGLU.yaml` | MSMHSA + CGLU |
| 252 | `yolo11-C3k2-PFG.yaml` | PFG |
| 253 | `yolo11-C3k2-PKI.yaml` | PKI |
| 254 | `yolo11-C3k2-PoolingFormer.yaml` | PoolingFormer |
| 255 | `yolo11-C3k2-PoolingFormer-CGLU.yaml` | PoolingFormer + CGLU |
| 256 | `yolo11-C3k2-PPA.yaml` | PPA |
| 257 | `yolo11-C3k2-RAB.yaml` | RAB |
| 258 | `yolo11-C3k2-RCB.yaml` | RCB |
| 259 | `yolo11-C3k2-RandomMixing.yaml` | 随机混合 |
| 260 | `yolo11-C3k2-RandomMixing-CGLU.yaml` | 随机混合 + CGLU |
| 261 | `yolo11-C3k2-RFAConv.yaml` | RFAConv (感受野自适应卷积) |
| 262 | `yolo11-C3k2-RFCAConv.yaml` | RFCAConv |
| 263 | `yolo11-C3k2-RFCBAMConv.yaml` | RFCBAMConv |
| 264 | `yolo11-C3k2-RMB.yaml` | RMB |
| 265 | `yolo11-C3k2-RMBC.yaml` | RMBC |
| 266 | `yolo11-C3k2-RMBC-LA.yaml` | RMBC + LA |
| 267 | `yolo11-C3k2-SAVSS.yaml` | SAVSS |
| 268 | `yolo11-C3k2-SBSM.yaml` | SBSM |
| 269 | `yolo11-C3k2-SFA.yaml` | SFA |
| 270 | `yolo11-C3k2-SFHF.yaml` | SFHF |
| 271 | `yolo11-C3k2-SFMB.yaml` | SFMB |
| 272 | `yolo11-C3k2-SHSA.yaml` | SHSA (空间-通道混合自注意力) |
| 273 | `yolo11-C3k2-SHSA-CGLU.yaml` | SHSA + CGLU |
| 274 | `yolo11-C3k2-SHSA-EPGO.yaml` | SHSA + EPGO |
| 275 | `yolo11-C3k2-SHSA-EPGO-CGLU.yaml` | SHSA + EPGO + CGLU |
| 276 | `yolo11-C3k2-SMAFB.yaml` | SMAFB |
| 277 | `yolo11-C3k2-SMAFB-CGLU.yaml` | SMAFB + CGLU |
| 278 | `yolo11-C3k2-SMB.yaml` | SMB |
| 279 | `yolo11-C3k2-SMPCGLU.yaml` | SMP + CGLU |
| 280 | `yolo11-C3k2-SMS.yaml` | SMS |
| 281 | `yolo11-C3k2-SPJFB.yaml` | SPJFB |
| 282 | `yolo11-C3k2-Star.yaml` | Star |
| 283 | `yolo11-C3k2-Star-CAA.yaml` | Star + CAA |
| 284 | `yolo11-C3k2-Strip.yaml` | Strip |
| 285 | `yolo11-C3k2-StripCGLU.yaml` | Strip + CGLU |
| 286 | `yolo11-C3k2-SWC.yaml` | SWC |
| 287 | `yolo11-C3k2-TSSA.yaml` | TSSA |
| 288 | `yolo11-C3k2-WDBB.yaml` | WDBB |

#### 1.7.4 重参数化 / 多分支模块
| # | 文件名 | 说明 |
|---|--------|------|
| 289 | `yolo11-C3k2-DBB.yaml` | DBB (多样化分支块) |
| 290 | `yolo11-C3k2-DBlock.yaml` | DBlock |
| 291 | `yolo11-C3k2-DeepDBB.yaml` | DeepDBB |
| 292 | `yolo11-C3k2-DRB.yaml` | DRB |
| 293 | `yolo11-C3k2-DRG.yaml` | DRG |
| 294 | `yolo11-C3k2-DTAB.yaml` | DTAB |
| 295 | `yolo11-C3k2-OREPA.yaml` | OREPA |
| 296 | `yolo11-C3k2-REPVGGOREPA.yaml` | RepVGG + OREPA |
| 297 | `yolo11-C3k2-RetBlock.yaml` | RetBlock |

#### 1.7.5 Mamba / VSS 系列 (状态空间模型)
| # | 文件名 | 说明 |
|---|--------|------|
| 298 | `yolo11-C3k2-EfficientVIM.yaml` | EfficientVIM (高效视觉状态空间) |
| 299 | `yolo11-C3k2-EfficientVIM-CGLU.yaml` | EfficientVIM + CGLU |
| 300 | `yolo11-C3k2-GroupMamba.yaml` | GroupMamba |
| 301 | `yolo11-C3k2-GroupMambaBlock.yaml` | GroupMambaBlock |
| 302 | `yolo11-C3k2-MambaOut.yaml` | MambaOut |
| 303 | `yolo11-C3k2-MambaOut-DSA.yaml` | MambaOut + DSA |
| 304 | `yolo11-C3k2-MambaOut-FDConv.yaml` | MambaOut + FDConv |
| 305 | `yolo11-C3k2-MambaOut-LSConv.yaml` | MambaOut + LSConv |
| 306 | `yolo11-C3k2-MambaOut-SFSC.yaml` | MambaOut + SFSC |
| 307 | `yolo11-C3k2-MambaOut-UniRepLK.yaml` | MambaOut + UniRepLK |
| 308 | `yolo11-C3k2-MambaVision.yaml` | MambaVision |
| 309 | `yolo11-C3k2-MBRConv3.yaml` | MBRConv (3x3) |
| 310 | `yolo11-C3k2-MBRConv5.yaml` | MBRConv (5x5) |
| 311 | `yolo11-C3k2-MobileMamba.yaml` | MobileMamba |
| 312 | `yolo11-C3k2-TinyVIM.yaml` | TinyVIM |
| 313 | `yolo11-C3k2-TransMamba.yaml` | TransMamba |
| 314 | `yolo11-C3k2-VSS.yaml` | VSS (视觉状态空间) |
| 315 | `yolo11-C3k2-VSSD.yaml` | VSSD |
| 316 | `yolo11-C3k2-GLSS2D.yaml` | GLSS2D |
| 317 | `yolo11-C3k2-GLVSS.yaml` | GLVSS |
| 318 | `yolo11-C3k2-LVMB.yaml` | LVMB |
| 319 | `yolo11-MobileMamba.yaml` | MobileMamba (Neck级) |

#### 1.7.6 iRMB / 反转残差移动块系列
| # | 文件名 | 说明 |
|---|--------|------|
| 320 | `yolo11-C3k2-iRMB.yaml` | iRMB |
| 321 | `yolo11-C3k2-iRMB-Cascaded.yaml` | iRMB Cascaded |
| 322 | `yolo11-C3k2-iRMB-DRB.yaml` | iRMB + DRB |
| 323 | `yolo11-C3k2-iRMB-SWC.yaml` | iRMB + SWC |

#### 1.7.7 FasterNet / 高效块系列
| # | 文件名 | 说明 |
|---|--------|------|
| 324 | `yolo11-C3k2-Faster.yaml` | FasterBlock |
| 325 | `yolo11-C3k2-Faster-CGLU.yaml` | FasterBlock + CGLU |
| 326 | `yolo11-C3k2-Faster-EMA.yaml` | FasterBlock + EMA |
| 327 | `yolo11-C3k2-Faster-KAN.yaml` | FasterBlock + KAN |
| 328 | `yolo11-C3k2-FasterFD.yaml` | FasterFD |
| 329 | `yolo11-C3k2-FasterSFSC.yaml` | FasterSFSC |

#### 1.7.8 KAN / 傅里叶变换系列
| # | 文件名 | 说明 |
|---|--------|------|
| 330 | `yolo11-C3k2-KAN.yaml` | KAN (Kolmogorov-Arnold 网络) |
| 331 | `yolo11-C3k2-DIMB-KAN.yaml` | DIMB + KAN |
| 332 | `yolo11-C3k2-fadc.yaml` | FADC (频域自适应卷积) |
| 333 | `yolo11-C3k2-FourierConv.yaml` | 傅里叶卷积 |
| 334 | `yolo11-C3k2-GlobalFilter.yaml` | 全局滤波器 (傅里叶域) |
| 335 | `yolo11-C3k2-Kat.yaml` | Kat (KAN-Attention) |

#### 1.7.9 大核卷积 / 感受野扩展
| # | 文件名 | 说明 |
|---|--------|------|
| 336 | `yolo11-C3k2-UniRepLKNetBlock.yaml` | UniRepLK (统一大核) |
| 337 | `yolo11-C3k2-EBlock.yaml` | EBlock |

#### 1.7.10 Transformer / 混合架构
| # | 文件名 | 说明 |
|---|--------|------|
| 338 | `yolo11-C3k2-IdentityFormer.yaml` | IdentityFormer |
| 339 | `yolo11-C3k2-IdentityFormer-CGLU.yaml` | IdentityFormer + CGLU |
| 340 | `yolo11-C3k2-TransMixer.yaml` | TransMixer |
| 341 | `yolo11-C3k2-MogaBlock.yaml` | MogaBlock |

#### 1.7.11 特征提取增强
| # | 文件名 | 说明 |
|---|--------|------|
| 342 | `yolo11-C3k2-EIEM.yaml` | EIEM |
| 343 | `yolo11-C3k2-ELGCA.yaml` | ELGCA |
| 344 | `yolo11-C3k2-ELGCACGLU.yaml` | ELGCA + CGLU |
| 345 | `yolo11-C3k2-FAT.yaml` | FAT |
| 346 | `yolo11-C3k2-FDConv.yaml` | FDConv |
| 347 | `yolo11-C3k2-FDT.yaml` | FDT |
| 348 | `yolo11-C3k2-FFCM.yaml` | FFCM |
| 349 | `yolo11-C3k2-FMABlock.yaml` | FMABlock |
| 350 | `yolo11-C3k2-FMB.yaml` | FMB |
| 351 | `yolo11-C3k2-GCConv.yaml` | GCConv (全局上下文卷积) |
| 352 | `yolo11-C3k2-GhostDynamicConv.yaml` | GhostDynamicConv |
| 353 | `yolo11-C3k2-HFERB.yaml` | HFERB |
| 354 | `yolo11-C3k2-HFRB.yaml` | HFRB |
| 355 | `yolo11-C3k2-IEL.yaml` | IEL |
| 356 | `yolo11-C3k2-JDPM.yaml` | JDPM |
| 357 | `yolo11-C3k2-LEGM.yaml` | LEGM |
| 358 | `yolo11-C3k2-LFE.yaml` | LFE |
| 359 | `yolo11-C3k2-LFEM.yaml` | LFEM |
| 360 | `yolo11-C3k2-MAC.yaml` | MAC |
| 361 | `yolo11-C3k2-MutilScaleEdgeInformationEnhance.yaml` | 多尺度边缘信息增强 |
| 362 | `yolo11-C3k2-MutilScaleEdgeInformationSelect.yaml` | 多尺度边缘信息选择 |
| 363 | `yolo11-C3k2-Parc.yaml` | Parc |
| 364 | `yolo11-C3k2-PartialNetBlock.yaml` | PartialNetBlock |
| 365 | `yolo11-C3k2-RVB.yaml` | RVB |
| 366 | `yolo11-C3k2-RVB-EMA.yaml` | RVB + EMA |
| 367 | `yolo11-C3k2-UniConv.yaml` | UniConv |

### 1.8 特殊任务配置
| # | 文件名 | 说明 |
|---|--------|------|
| 368 | `yolo11-p2.yaml` | P2 增强 (高分辨率) |
| 369 | `yolo11-p6.yaml` | P6 增强 (大物体) |
| 370 | `yolo11-p6-CTrans.yaml` | P6 + CTrans |
| 371 | `yolo11-v7DS.yaml` | YOLOv7 风格下采样 |
| 372 | `yolo11-nmsfree.yaml` | NMS-Free |
| 373 | `yolo11-fsa.yaml` | FSA |
| 374 | `yolo11-mpcafsa.yaml` | MPCA + FSA |
| 375 | `yolo11-msga.yaml` | MSGA |
| 376 | `yolo11-LCA.yaml` | LCA (局部上下文聚合) |
| 377 | `yolo11-LDConv.yaml` | LDConv (局部动态卷积) |
| 378 | `yolo11-PSConv.yaml` | PSConv |
| 379 | `yolo11-KernelWarehouse.yaml` | KernelWarehouse |
| 380 | `yolo11-LSKNet.yaml` | LSKNet (大核选择网络) |
| 381 | `yolo11-LSCD.yaml` | LSCD |
| 382 | `yolo11-LSCSBD.yaml` | LSCSBD |
| 383 | `yolo11-LSDECD.yaml` | LSDECD |
| 384 | `yolo11-LSCD-LQE.yaml` | LSCD + LQE |
| 385 | `yolo11-RSCD.yaml` | RSCD |
| 386 | `yolo11-LADH.yaml` | LADH |
| 387 | `yolo11-DTAB.yaml` | DTAB |
| 388 | `yolo11-FDT.yaml` | FDT |
| 389 | `yolo11-GCConv.yaml` | GCConv |
| 390 | `yolo11-FourierConv.yaml` | FourierConv |

### 1.9 Head 增强 (任务感知)
| # | 文件名 | 说明 |
|---|--------|------|
| 391 | `yolo11-starnet-C3k2-Star-LSCD.yaml` | StarNet + Star + LSCD |
| 392 | `yolo11-MAN.yaml` | MAN |
| 393 | `yolo11-MAN-Faster.yaml` | MAN + Faster |
| 394 | `yolo11-MAN-FasterCGLU.yaml` | MAN + Faster + CGLU |
| 395 | `yolo11-MAN-FasterCGLU-WFU.yaml` | MAN + Faster + CGLU + WFU |
| 396 | `yolo11-MAN-GCConv.yaml` | MAN + GCConv |
| 397 | `yolo11-MAN-Star.yaml` | MAN + Star |
| 398 | `yolo11-CA-HSFPN.yaml` | CA + HSFPN |
| 399 | `yolo11-CAA-HSFPN.yaml` | CAA + HSFPN |
| 400 | `yolo11-ELA-HSFPN.yaml` | ELA + HSFPN |
| 401 | `yolo11-ELA-HSFPN-TADDH.yaml` | ELA + HSFPN + TADDH |

### 1.10 任务专属配置
#### OBB (旋转检测)
| # | 文件名 | 说明 |
|---|--------|------|
| 402 | `yolo11-obb.yaml` | OBB 基线 |
| 403 | `yolo11-obb-LADH.yaml` | OBB + LADH |
| 404 | `yolo11-obb-LQE.yaml` | OBB + LQE |
| 405 | `yolo11-obb-LSCD.yaml` | OBB + LSCD |
| 406 | `yolo11-obb-LSCD-LQE.yaml` | OBB + LSCD + LQE |
| 407 | `yolo11-obb-LSCSBD.yaml` | OBB + LSCSBD |
| 408 | `yolo11-obb-LSDECD.yaml` | OBB + LSDECD |
| 409 | `yolo11-obb-RSCD.yaml` | OBB + RSCD |
| 410 | `yolo11-obb-TADDH.yaml` | OBB + TADDH |

#### Pose (关键点)
| # | 文件名 | 说明 |
|---|--------|------|
| 411 | `yolo11-pose.yaml` | Pose 基线 |
| 412 | `yolo11-pose-LADH.yaml` | Pose + LADH |
| 413 | `yolo11-pose-LQE.yaml` | Pose + LQE |
| 414 | `yolo11-pose-LSCD.yaml` | Pose + LSCD |
| 415 | `yolo11-pose-LSCD-LQE.yaml` | Pose + LSCD + LQE |
| 416 | `yolo11-pose-LSCSBD.yaml` | Pose + LSCSBD |
| 417 | `yolo11-pose-LSDECD.yaml` | Pose + LSDECD |
| 418 | `yolo11-pose-RSCD.yaml` | Pose + RSCD |
| 419 | `yolo11-pose-TADDH.yaml` | Pose + TADDH |

#### Segment (实例分割)
| # | 文件名 | 说明 |
|---|--------|------|
| 420 | `yolo11-seg.yaml` | Seg 基线 |
| 421 | `yolo11-seg-EfficientHead.yaml` | Seg + EfficientHead |
| 422 | `yolo11-seg-LADH.yaml` | Seg + LADH |
| 423 | `yolo11-seg-LQE.yaml` | Seg + LQE |
| 424 | `yolo11-seg-LSCD.yaml` | Seg + LSCD |
| 425 | `yolo11-seg-LSCD-LQE.yaml` | Seg + LSCD + LQE |
| 426 | `yolo11-seg-LSCSBD.yaml` | Seg + LSCSBD |
| 427 | `yolo11-seg-LSDECD.yaml` | Seg + LSDECD |
| 428 | `yolo11-seg-RSCD.yaml` | Seg + RSCD |
| 429 | `yolo11-seg-TADDH.yaml` | Seg + TADDH |

### 1.11 分类 (cls)
| # | 文件名 | 说明 |
|---|--------|------|
| 430 | `yolo11-cls.yaml` | 分类任务配置 |

### 1.12 基线 & 出厂配置
| # | 文件名 | 说明 |
|---|--------|------|
| 431 | `yolo11.yaml` | YOLO11 出厂基线 |
| 432 | `yolo11-wConv.yaml` | wConv 变体 |

---

## 二、分割模型 (Segment Novel) — `seg_novel/` 子目录

专门为实例分割任务设计的 novel 模块替换配置：

| # | 文件名 | 核心改进 + 分割头 |
|---|--------|------------------|
| 1 | `yolo11-seg-C2PSA-Mona.yaml` | C2PSA + Mona 注意力 |
| 2 | `yolo11-seg-C3k2-AKConv.yaml` | AKConv 自适应卷积 |
| 3 | `yolo11-seg-C3k2-DCNV3.yaml` | DCNv3 可变形卷积 |
| 4 | `yolo11-seg-C3k2-DCNV4.yaml` | DCNv4 可变形卷积 |
| 5 | `yolo11-seg-C3k2-DIMB-KAN.yaml` | DIMB + KAN |
| 6 | `yolo11-seg-C3k2-DynamicConv.yaml` | 动态卷积 |
| 7 | `yolo11-seg-C3k2-DynamicFilter.yaml` | 动态滤波器 |
| 8 | `yolo11-seg-C3k2-DySnakeConv.yaml` | 动态蛇形卷积 |
| 9 | `yolo11-seg-C3k2-EfficientVIM.yaml` | EfficientVIM |
| 10 | `yolo11-seg-C3k2-EfficientVIM-CGLU.yaml` | EfficientVIM + CGLU |
| 11 | `yolo11-seg-C3k2-fadc.yaml` | 频域自适应卷积 |
| 12 | `yolo11-seg-C3k2-GroupMamba.yaml` | GroupMamba |
| 13 | `yolo11-seg-C3k2-GroupMambaBlock.yaml` | GroupMambaBlock |
| 14 | `yolo11-seg-C3k2-iRMB.yaml` | iRMB |
| 15 | `yolo11-seg-C3k2-iRMB-Cascaded.yaml` | iRMB Cascaded |
| 16 | `yolo11-seg-C3k2-iRMB-DRB.yaml` | iRMB + DRB |
| 17 | `yolo11-seg-C3k2-iRMB-SWC.yaml` | iRMB + SWC |
| 18 | `yolo11-seg-C3k2-KAN.yaml` | KAN |
| 19 | `yolo11-seg-C3k2-MambaOut.yaml` | MambaOut |
| 20 | `yolo11-seg-C3k2-MambaVision.yaml` | MambaVision |
| 21 | `yolo11-seg-C3k2-MobileMamba.yaml` | MobileMamba |
| 22 | `yolo11-seg-C3k2-PConv.yaml` | PConv 部分卷积 |

---

## 三、按改进方向分类的快速索引

### A. 分割任务专项 (seg_novel/ 目录内)
直接适用于 bolt 装配场景的实例分割模型改进，共 22 个。

### B. 注意力机制增强
`C2PSA-*` (13个), `C3k2-*-Attn` 系列, `SHSA-*`, `EMA`, `DLKA`, `MLCA`, `LSKNet`

### C. 可变形/动态卷积
`DCNV2-DCNV4` (4个), `DySnakeConv`, `DynamicConv`, `DynamicFilter`, `ODConv`, `AKConv`

### D. 状态空间模型 (Mamba/VSS)
`EfficientVIM`, `GroupMamba`, `MambaOut`, `MambaVision`, `MobileMamba`, `VSS`, `VSSD`, `TinyVIM`

### E. 轻量化 Neck
`SlimNeck`, `PConv`, `Faster-*`, `Ghost*`, `iRMB-*`

### F. 特征融合增强
`AFPN-*`, `BiFPN-*`, `Gold-YOLO`, `HSFPN`, `MAFPN`, `FDPN`, `GFPN`, `CARAFE`, `DySample`

### G. KAN / 频域方法
`KAN`, `DIMB-KAN`, `fadc`, `FourierConv`, `GlobalFilter`, `Kat`

### H. 检测头增强
`DyHead`, `EfficientHead`, `SEAMHead`, `LQEHead`, `LADH`, `LSCD`, `TADDH`

### I. 大核卷积
`UniRepLKNetBlock`, `LSKNet`, `DLKA`, `SPPF-LSKA`

---

> **文件路径**: `ultralytics-yolo11-main/ultralytics/cfg/models/11/`
> **使用方法**: `yolo train model=yolo11-C3k2-xxx.yaml data=...`