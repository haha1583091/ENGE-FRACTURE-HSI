import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class BetterHSIAugment:
    def __init__(
        self,
        h_flip_prob=0.5,
        v_flip_prob=0.3,
        noise_prob=0.2,
        noise_std=0.005,
        scale_jitter_prob=0.25,
        scale_range=(0.95, 1.05),
    ):
        self.h_flip_prob = h_flip_prob
        self.v_flip_prob = v_flip_prob
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.scale_jitter_prob = scale_jitter_prob
        self.scale_range = scale_range

    def __call__(self, img, mask):
        if random.random() < self.h_flip_prob:
            img = np.flip(img, axis=3).copy()
            mask = np.flip(mask, axis=1).copy()

        if random.random() < self.v_flip_prob:
            img = np.flip(img, axis=2).copy()
            mask = np.flip(mask, axis=0).copy()

        if random.random() < self.scale_jitter_prob:
            s = random.uniform(*self.scale_range)
            img = np.clip(img * s, 0.0, 1.0)

        if random.random() < self.noise_prob:
            noise = np.random.normal(0, self.noise_std, size=img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)

        return img, mask



class LegacyEqualMSSA(nn.Module):
    def __init__(self, in_channels, dilation_rates=(1, 2, 3), out_channels=8):
        super().__init__()
        self.d_convs = nn.ModuleList([
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=d,
                dilation=d,
                bias=False
            )
            for d in dilation_rates
        ])
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.res = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        res = self.res(x)
        d_outs = [conv(x) for conv in self.d_convs]
        x = torch.stack(d_outs, dim=0).mean(dim=0)
        x = self.bn(x)
        x = x + res
        return self.relu(x)


class ConvBNReLU3d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class LegacyEqualStripRefineHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=(1, 7), padding=(0, 3), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=(1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(48, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x = torch.cat([x1, x2, x3], dim=1)
        return self.fuse(x)


# =========================================================
# 10. 带边界辅助分支的网络（输出 logits）
# =========================================================
class AStripCrackSeg64EdgeLogits(nn.Module):
    def __init__(self, bands, base=8):
        super().__init__()
        self.bands = bands

        self.enc1 = nn.Sequential(
            nn.Conv3d(1, base, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(base),
            nn.ReLU(inplace=True),
            LegacyEqualMSSA(base, out_channels=base)
        )
        self.pool1 = nn.MaxPool3d((1, 1, 2), stride=(1, 1, 2))

        self.enc2 = nn.Sequential(
            nn.Conv3d(base, base * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(base * 2),
            nn.ReLU(inplace=True),
            LegacyEqualMSSA(base * 2, out_channels=base * 2)
        )
        self.pool2 = nn.MaxPool3d((1, 1, 2), stride=(1, 1, 2))

        self.enc3 = nn.Sequential(
            nn.Conv3d(base * 2, base * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(base * 4),
            nn.ReLU(inplace=True),
            LegacyEqualMSSA(base * 4, out_channels=base * 4)
        )

        self.up1 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=(1, 1, 2), stride=(1, 1, 2))
        self.fuse1 = nn.Sequential(
            ConvBNReLU3d(base * 4, base * 2, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            ConvBNReLU3d(base * 2, base * 2, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        )

        self.up2 = nn.ConvTranspose3d(base * 2, base, kernel_size=(1, 1, 2), stride=(1, 1, 2))

        self.main_proj = nn.Sequential(
            nn.Conv2d(base * bands, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.strip_refine = LegacyEqualStripRefineHead(32)

        # 主分割头（logits）
        self.seg_head = nn.Conv2d(16, 1, kernel_size=1)

        # 边界辅助头（logits）
        self.edge_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, x):
        input_h = x.shape[-2]
        input_w = x.shape[-1]

        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)

        d1 = self.up1(e3)
        if d1.shape[2:] != e2.shape[2:]:
            d1 = F.interpolate(d1, size=e2.shape[2:], mode='trilinear', align_corners=False)

        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.fuse1(d1)

        d2 = self.up2(d1)
        if d2.shape[2:] != e1.shape[2:]:
            d2 = F.interpolate(d2, size=e1.shape[2:], mode='trilinear', align_corners=False)

        b, c, d, h, w = d2.shape
        feat2d = d2.reshape(b, c * d, h, w)

        feat2d = self.main_proj(feat2d)
        feat2d = self.strip_refine(feat2d)

        mask_logits = self.seg_head(feat2d)
        edge_logits = self.edge_head(feat2d)

        mask_logits = F.interpolate(mask_logits, size=(input_h, input_w), mode="bilinear", align_corners=False)
        edge_logits = F.interpolate(edge_logits, size=(input_h, input_w), mode="bilinear", align_corners=False)

        return mask_logits, edge_logits


# =========================================================
# 11. 边界标签生成
# =========================================================
def generate_edge_target(mask, kernel_size=3):
    """
    mask: [B, H, W]
    return: [B, 1, H, W]
    """
    mask = mask.unsqueeze(1)
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    edge = (dilated - eroded > 0).float()
    return edge


# =========================================================
# 12. 损失函数（logits 版）
# =========================================================
class DiceLossFromLogits(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)

        if prob.dim() == 4 and prob.size(1) == 1:
            prob = prob.squeeze(1)
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)

        intersection = (prob * target).sum()
        union = prob.sum() + target.sum()
        dice = (2 * intersection + self.eps) / (union + self.eps)
        return 1 - dice


class TverskyLossFromLogits(nn.Module):
    def __init__(self, alpha=0.55, beta=0.45, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)

        if prob.dim() == 4 and prob.size(1) == 1:
            prob = prob.squeeze(1)
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)

        tp = (prob * target).sum()
        fp = (prob * (1 - target)).sum()
        fn = ((1 - prob) * target).sum()
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1 - tversky


class SegLossFromLogits(nn.Module):
    def __init__(self, bce_weight=0.4, dice_weight=0.3, tversky_weight=0.3, pos_weight=2.0):
        super().__init__()
        self.dice = DiceLossFromLogits()
        self.tversky = TverskyLossFromLogits(alpha=0.4, beta=0.6)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight
        self.pos_weight = pos_weight

    def forward(self, logits, target):
        target_ = target.unsqueeze(1)

        weight_map = 1.0 + (self.pos_weight - 1.0) * target_
        bce_loss = F.binary_cross_entropy_with_logits(logits, target_, weight=weight_map)

        dice_loss = self.dice(logits, target)
        tversky_loss = self.tversky(logits, target)

        return (
            self.bce_weight * bce_loss +
            self.dice_weight * dice_loss +
            self.tversky_weight * tversky_loss
        )


class EdgeLossFromLogits(nn.Module):
    def __init__(self, bce_weight=0.7, dice_weight=0.3, pos_weight=3.0):
        super().__init__()
        self.dice = DiceLossFromLogits()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight = pos_weight

    def forward(self, logits, target):
        weight_map = 1.0 + (self.pos_weight - 1.0) * target
        bce_loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight_map)
        dice_loss = self.dice(logits, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class JointSegEdgeLossFromLogits(nn.Module):
    def __init__(self, edge_loss_weight=0.25):
        super().__init__()
        self.seg_loss = SegLossFromLogits(
            bce_weight=0.4,
            dice_weight=0.3,
            tversky_weight=0.3,
            pos_weight=2.0
        )
        self.edge_loss = EdgeLossFromLogits(
            bce_weight=0.7,
            dice_weight=0.3,
            pos_weight=3.0
        )
        self.edge_loss_weight = edge_loss_weight

    def forward(self, preds, target):
        mask_logits, edge_logits = preds
        edge_target = generate_edge_target(target)

        seg = self.seg_loss(mask_logits, target)
        edge = self.edge_loss(edge_logits, edge_target)
        total = seg + self.edge_loss_weight * edge
        return total




# Exact network definitions copied from xunlian/train_3sfnet_reu_sampling_ALL.py.
class MSSA(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.local_convs=nn.ModuleList([nn.Conv3d(channels,channels,3,padding=d,dilation=d,bias=False) for d in (1,2,3)])
        self.feature_gate=nn.Linear(channels,3)
        nn.init.zeros_(self.feature_gate.weight);nn.init.zeros_(self.feature_gate.bias)
        self.bn=nn.BatchNorm3d(channels);self.act=nn.ReLU(inplace=True)
    def forward(self,x):
        w=torch.softmax(self.feature_gate(x.mean((2,3,4))),dim=1)
        feat=sum(conv(x)*w[:,i,None,None,None,None] for i,conv in enumerate(self.local_convs))
        return self.act(self.bn(feat)+x)


class Conv3(nn.Module):
    def __init__(self,a,b,k,p):
        super().__init__();self.seq=nn.Sequential(nn.Conv3d(a,b,k,padding=p,bias=False),nn.BatchNorm3d(b),nn.ReLU(inplace=True))
    def forward(self,x):return self.seq(x)


class StripRefineHead(nn.Module):
    def __init__(self,cin=32):
        super().__init__()
        self.b1=nn.Sequential(nn.Conv2d(cin,16,(1,7),padding=(0,3),bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True))
        self.b2=nn.Sequential(nn.Conv2d(cin,16,(1,15),padding=(0,7),bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True))
        self.b3=nn.Sequential(nn.Conv2d(cin,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True))
        self.fuse=nn.Sequential(nn.Conv2d(48,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True))
    def forward(self,x):return self.fuse(torch.cat((self.b1(x),self.b2(x),self.b3(x)),1))


class Original3SFNet(nn.Module):
    """与先前CSR代码的骨干、MSSA、原始SRM、分割头、EPH完全一致。"""
    def __init__(self,bands=64,base=8):
        super().__init__()
        self.c1=Conv3(1,base,3,1);self.m1=MSSA(base)
        self.c2=Conv3(base,base*2,3,1);self.m2=MSSA(base*2)
        self.c3=Conv3(base*2,base*4,3,1);self.m3=MSSA(base*4)
        self.pool=nn.MaxPool3d((1,1,2),stride=(1,1,2))
        self.up1=nn.ConvTranspose3d(base*4,base*2,(1,1,2),stride=(1,1,2))
        self.fuse1=nn.Sequential(Conv3(base*4,base*2,(1,3,3),(0,1,1)),Conv3(base*2,base*2,(1,3,3),(0,1,1)))
        self.up2=nn.ConvTranspose3d(base*2,base,(1,1,2),stride=(1,1,2))
        self.proj=nn.Sequential(nn.Conv2d(base*bands,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),
                                nn.Conv2d(64,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.refine=StripRefineHead(32)
        self.seg_head=nn.Conv2d(16,1,1)
        self.edge_head=nn.Sequential(nn.Conv2d(16,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True),nn.Conv2d(16,1,1))
    def forward(self,x):
        h,w=x.shape[-2:]
        e1=self.m1(self.c1(x));e2=self.m2(self.c2(self.pool(e1)));e3=self.m3(self.c3(self.pool(e2)))
        d1=self.up1(e3)
        if d1.shape[2:]!=e2.shape[2:]:d1=F.interpolate(d1,size=e2.shape[2:],mode='trilinear',align_corners=False)
        d1=self.fuse1(torch.cat((d1,e2),1))
        d2=self.up2(d1)
        if d2.shape[2:]!=e1.shape[2:]:d2=F.interpolate(d2,size=e1.shape[2:],mode='trilinear',align_corners=False)
        b,c,d,hh,ww=d2.shape
        feat=self.refine(self.proj(d2.reshape(b,c*d,hh,ww)))
        return F.interpolate(self.seg_head(feat),(h,w),mode='bilinear',align_corners=False),F.interpolate(self.edge_head(feat),(h,w),mode='bilinear',align_corners=False)


# V3: local scale gating, residual strip refinement, supervised edge feedback.
class LocalMSSA(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.local_convs=nn.ModuleList([nn.Conv3d(c,c,3,padding=d,dilation=d,bias=False) for d in (1,2,3)])
        self.feature_gate=nn.Conv2d(c,3,1)
        nn.init.zeros_(self.feature_gate.weight);nn.init.zeros_(self.feature_gate.bias)
        self.bn=nn.BatchNorm3d(c)
        self.gain=nn.Parameter(torch.tensor(0.0))
    def forward(self,x):
        w=self.feature_gate(x.mean(dim=2)).softmax(dim=1)
        z=sum(conv(x)*w[:,i:i+1].unsqueeze(2) for i,conv in enumerate(self.local_convs))
        return F.relu(x+self.gain.sigmoid()*self.bn(z))

class ResidualSRM(nn.Module):
    def __init__(self):
        super().__init__()
        def branch(k,p):return nn.Sequential(nn.Conv2d(32,16,k,padding=p,bias=False),nn.BatchNorm2d(16),nn.ReLU())
        self.b3=branch(3,1)
        self.b1=branch((1,7),(0,3));self.b2=branch((1,15),(0,7))
        self.fuse=nn.Sequential(nn.Conv2d(48,16,3,padding=1,bias=False),nn.BatchNorm2d(16))
        self.gate=nn.Conv2d(48,1,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
    def forward(self,x):
        local=self.b3(x);z=torch.cat((self.b1(x),self.b2(x),local),1)
        return F.relu(local+self.gate(z).sigmoid()*self.fuse(z))

class EdgeFeedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(16,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU())
        self.logit=nn.Conv2d(16,1,1)
        self.project=nn.Conv2d(16,16,1,bias=False)
        self.gain=nn.Parameter(torch.tensor(-1.0))
    def forward(self,x):
        e=self.features(x);p=self.logit(e)
        return x+self.gain.sigmoid()*p.sigmoid()*self.project(e),p

class V3NoREU(nn.Module):
    def __init__(self,bands=64,mssa=True,srm=True,edge=True):
        super().__init__();base=8
        # Construct common layers in the same order for all ablations.
        self.c1=Conv3(1,base,3,1);self.m1=LocalMSSA(base)
        self.c2=Conv3(base,base*2,3,1);self.m2=LocalMSSA(base*2)
        self.c3=Conv3(base*2,base*4,3,1);self.m3=LocalMSSA(base*4)
        self.pool=nn.MaxPool3d((1,1,2),stride=(1,1,2))
        self.up1=nn.ConvTranspose3d(base*4,base*2,(1,1,2),stride=(1,1,2))
        self.fuse1=nn.Sequential(Conv3(base*4,base*2,(1,3,3),(0,1,1)),Conv3(base*2,base*2,(1,3,3),(0,1,1)))
        self.up2=nn.ConvTranspose3d(base*2,base,(1,1,2),stride=(1,1,2))
        self.proj=nn.Sequential(nn.Conv2d(base*bands,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.Conv2d(64,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU())
        self.refine=ResidualSRM();self.seg_head=nn.Conv2d(16,1,1);self.edge_head=EdgeFeedback()
        if not mssa:self.m1=self.m2=self.m3=nn.Identity()
        if not srm:self.refine=self.refine.b3
        if not edge:self.edge_head=None
    def forward(self,x):
        e1=self.m1(self.c1(x));e2=self.m2(self.c2(self.pool(e1)));e3=self.m3(self.c3(self.pool(e2)))
        d1=self.up1(e3)
        if d1.shape[2:]!=e2.shape[2:]:d1=F.interpolate(d1,size=e2.shape[2:],mode='trilinear',align_corners=False)
        d1=self.fuse1(torch.cat((d1,e2),1));d2=self.up2(d1)
        if d2.shape[2:]!=e1.shape[2:]:d2=F.interpolate(d2,size=e1.shape[2:],mode='trilinear',align_corners=False)
        b,c,d,h,w=d2.shape;f=self.refine(self.proj(d2.reshape(b,c*d,h,w)))
        edge=None
        if self.edge_head is not None:f,edge=self.edge_head(f)
        return self.seg_head(f),edge


class Paper3SFNet(AStripCrackSeg64EdgeLogits):
    """Submitted Eq. (3): equal-weight MSSA. Preserve full forward and initialization."""
    def __init__(self,bands=64,mssa=True,srm=True,edge=True):
        super().__init__(bands)
        if not mssa:
            for enc in (self.enc1,self.enc2,self.enc3):enc[3]=nn.Identity()
        if not srm:self.strip_refine=self.strip_refine.branch3
        if not edge:self.edge_head=None
    def forward(self,x):
        e1=self.enc1(x);e2=self.enc2(self.pool1(e1));e3=self.enc3(self.pool2(e2))
        d1=self.up1(e3)
        if d1.shape[2:]!=e2.shape[2:]:d1=F.interpolate(d1,size=e2.shape[2:],mode='trilinear',align_corners=False)
        d1=self.fuse1(torch.cat((d1,e2),1));d2=self.up2(d1)
        if d2.shape[2:]!=e1.shape[2:]:d2=F.interpolate(d2,size=e1.shape[2:],mode='trilinear',align_corners=False)
        b,c,d,h,w=d2.shape;f=self.strip_refine(self.main_proj(d2.reshape(b,c*d,h,w)))
        seg=F.interpolate(self.seg_head(f),size=x.shape[-2:],mode='bilinear',align_corners=False)
        edge=None if self.edge_head is None else F.interpolate(self.edge_head(f),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return seg,edge

class UploadedAdaptive3SFNet(Original3SFNet):
    """Uploaded xunlian/REU ablation architecture, without REU sampling."""
    def __init__(self,bands=64,mssa=True,srm=True,edge=True):
        super().__init__(bands)
        if not mssa:self.m1=self.m2=self.m3=nn.Identity()
        if not srm:self.refine=self.refine.b3
        if not edge:self.edge_head=None
    def forward(self,x):
        e1=self.m1(self.c1(x));e2=self.m2(self.c2(self.pool(e1)));e3=self.m3(self.c3(self.pool(e2)))
        d1=self.up1(e3)
        if d1.shape[2:]!=e2.shape[2:]:d1=F.interpolate(d1,size=e2.shape[2:],mode='trilinear',align_corners=False)
        d1=self.fuse1(torch.cat((d1,e2),1));d2=self.up2(d1)
        if d2.shape[2:]!=e1.shape[2:]:d2=F.interpolate(d2,size=e1.shape[2:],mode='trilinear',align_corners=False)
        b,c,d,h,w=d2.shape;f=self.refine(self.proj(d2.reshape(b,c*d,h,w)))
        seg=F.interpolate(self.seg_head(f),size=x.shape[-2:],mode='bilinear',align_corners=False)
        edge=None if self.edge_head is None else F.interpolate(self.edge_head(f),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return seg,edge


class UploadedFeedback3SFNet(UploadedAdaptive3SFNet):
    """Original adaptive MSSA and SRM; only add bounded edge feedback."""
    def __init__(self,bands=64,mssa=True,srm=True,edge=True):
        super().__init__(bands,mssa,srm,edge=True)
        self.edge_project=nn.Conv2d(16,16,1,bias=False)
        self.edge_gain=nn.Parameter(torch.tensor(-2.0))
        if not edge:
            self.edge_head=None;self.edge_project=None;self.register_parameter('edge_gain',None)
    def forward(self,x):
        e1=self.m1(self.c1(x));e2=self.m2(self.c2(self.pool(e1)));e3=self.m3(self.c3(self.pool(e2)))
        d1=self.up1(e3)
        if d1.shape[2:]!=e2.shape[2:]:d1=F.interpolate(d1,size=e2.shape[2:],mode='trilinear',align_corners=False)
        d1=self.fuse1(torch.cat((d1,e2),1));d2=self.up2(d1)
        if d2.shape[2:]!=e1.shape[2:]:d2=F.interpolate(d2,size=e1.shape[2:],mode='trilinear',align_corners=False)
        b,c,d,h,w=d2.shape;f=self.refine(self.proj(d2.reshape(b,c*d,h,w)))
        edge=None
        if self.edge_head is not None:
            e=self.edge_head[:-1](f);edge=self.edge_head[-1](e)
            f=f+self.edge_gain.sigmoid()*edge.sigmoid()*self.edge_project(e)
        return self.seg_head(f),edge
