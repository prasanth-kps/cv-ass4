import math
import torch
import torchvision

from torchvision.models import resnet
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelP6P7
from torchvision.ops.boxes import batched_nms

import torch
from torch import nn
from torch.nn import functional as F

# point generator
from .point_generator import PointGenerator

# input / output transforms
from .transforms import GeneralizedRCNNTransform

# loss functions
from .losses import sigmoid_focal_loss, giou_loss


class FCOSClassificationHead(nn.Module):
    """
    A classification head for FCOS with convolutions and group norms

    Args:
        in_channels (int): number of channels of the input feature.
        num_classes (int): number of classes to be predicted
        num_convs (Optional[int]): number of conv layer. Default: 2.
        prior_probability (Optional[float]): probability of prior. Default: 0.01.
    """

    def __init__(self, in_channels, num_classes, num_convs=3, prior_probability=0.01):
        super().__init__()
        self.num_classes = num_classes

        conv = []
        for _ in range(num_convs):
            conv.append(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
            )
            conv.append(nn.GroupNorm(16, in_channels))
            conv.append(nn.ReLU())
        self.conv = nn.Sequential(*conv)

        # A separate background category is not needed, as later we will consider
        # C binary classfication problems here (using sigmoid focal loss)
        self.cls_logits = nn.Conv2d(
            in_channels, num_classes, kernel_size=3, stride=1, padding=1
        )
        torch.nn.init.normal_(self.cls_logits.weight, std=0.01)
        # see Sec 3.3 in "Focal Loss for Dense Object Detection'
        torch.nn.init.constant_(
            self.cls_logits.bias, -math.log((1 - prior_probability) / prior_probability)
        )

    def forward(self, x):
        """
        The head will be applied to all levels of the feature pyramid, and predict 
        a single logit for each location on every feature location.

        Without pertumation, the results will be a list of tensors in increasing
        depth order, i.e., output[0] will be the feature map with highest resolution
        and output[-1] will the featuer map with lowest resolution. The list length is
        equal to the number of pyramid levels. Each tensor in the list will be
        of size N x C x H x W, storing the classification logits (scores).

        """
        outputs = tuple()
        for feats in x:
            out = self.conv(feats)
            out = self.cls_logits(out)
            outputs += (out, )
        return outputs


class FCOSRegressionHead(nn.Module):
    """
    A regression head for FCOS with convolutions and group norms.
    This head predicts
    (a) the distances from each location (assuming foreground) to a box
    (b) a center-ness score

    Args:
        in_channels (int): number of channels of the input feature.
        num_convs (Optional[int]): number of conv layer. Default: 2.
    """

    def __init__(self, in_channels, num_convs=3):
        super().__init__()
        conv = []
        for _ in range(num_convs):
            conv.append(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
            )
            conv.append(nn.GroupNorm(16, in_channels))
            conv.append(nn.ReLU())
        self.conv = nn.Sequential(*conv)

        # regression outputs must be positive
        self.bbox_reg = nn.Sequential(
            nn.Conv2d(in_channels, 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.bbox_ctrness = nn.Conv2d(
            in_channels, 1, kernel_size=3, stride=1, padding=1
        )

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            torch.nn.init.normal_(m.weight, std=0.01)
            torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        The logic is rather similar to FCOSClassificationHead. The key difference is 
        that this head bundles both regression outputs and the center-ness scores.

        Without pertumation, the results will be two lists of tensors in increasing
        depth order, corresponding to regression outputs and center-ness scores.
        Again, the list length is equal to the number of pyramid levels.
        Each tensor in the list will of size N x 4 x H x W (regression)
        or N x 1 x H x W (center-ness).

        """
        reg_outputs = tuple()
        ctr_outputs = tuple()
        for feats in x:
            out = self.conv(feats)
            reg_out = self.bbox_reg(out)
            ctr_out = self.bbox_ctrness(out)
            reg_outputs += (reg_out, )
            ctr_outputs += (ctr_out, )
        return reg_outputs, ctr_outputs


class FCOS(nn.Module):
    """
    Implementation of Fully Convolutional One-Stage (FOCS) object detector,
    as desribed in the journal paper: https://arxiv.org/abs/2006.09214

    Args:
        backbone (string): backbone network, only ResNet18 is supported
        backbone_freeze_bn (bool): if to freeze batch norm in the backbone
        backbone_out_feats (List[string]): output feature maps from the backbone network
        backbone_out_feats_dims (List[int]): backbone output features dimensions
        (in increasing depth order)

        fpn_feats_dim (int): output feature dimension from FPN in increasing depth order
        fpn_strides (List[int]): feature stride for each pyramid level in FPN
        num_classes (int): number of output classes of the model (excluding the background)
        regression_range (List[Tuple[int, int]]): box regression range on each level of the pyramid
        in increasing depth order. E.g., [[0, 32], [32 64]] means that the first level
        of FPN (highest feature resolution) will predict boxes with width and height in range of [0, 32],
        and the second level in the range of [32, 64].

        img_min_size (List[int]): minimum sizes of the image to be rescaled before feeding it to the backbone
        img_max_size (int): maximum size of the image to be rescaled before feeding it to the backbone
        img_mean (Tuple[float, float, float]): mean values used for input normalization.
        img_std (Tuple[float, float, float]): std values used for input normalization.

        train_cfg (Dict): dictionary that specifies training configs, including
            center_sampling_radius (int): radius of the "center" of a groundtruth box,
            within which all anchor points are labeled positive.

        test_cfg (Dict): dictionary that specifies test configs, including
            score_thresh (float): Score threshold used for postprocessing the detections.
            nms_thresh (float): NMS threshold used for postprocessing the detections.
            detections_per_img (int): Number of best detections to keep after NMS.
            topk_candidates (int): Number of best detections to keep before NMS.

        * If a new parameter is added in config.py or yaml file, they will need to be defined here.
    """

    def __init__(
        self,
        backbone,
        backbone_freeze_bn,
        backbone_out_feats,
        backbone_out_feats_dims,
        fpn_feats_dim,
        fpn_strides,
        num_classes,
        regression_range,
        img_min_size,
        img_max_size,
        img_mean,
        img_std,
        train_cfg,
        test_cfg,
    ):
        super().__init__()
        assert backbone in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")
        self.backbone_name = backbone
        self.backbone_freeze_bn = backbone_freeze_bn
        self.fpn_strides = fpn_strides
        self.num_classes = num_classes
        self.regression_range = regression_range

        return_nodes = {}
        for feat in backbone_out_feats:
            return_nodes.update({feat: feat})

        # backbone network
        backbone_model = resnet.__dict__[backbone](weights="IMAGENET1K_V1")
        self.backbone = create_feature_extractor(
            backbone_model, return_nodes=return_nodes
        )

        # feature pyramid network (FPN)
        self.fpn = FeaturePyramidNetwork(
            backbone_out_feats_dims,
            out_channels=fpn_feats_dim,
            extra_blocks=LastLevelP6P7(fpn_feats_dim, fpn_feats_dim)
        )

        # point generator will create a set of points on the 2D image plane
        self.point_generator = PointGenerator(
            img_max_size, fpn_strides, regression_range
        )

        # classification and regression head
        self.cls_head = FCOSClassificationHead(fpn_feats_dim, num_classes)
        self.reg_head = FCOSRegressionHead(fpn_feats_dim)

        # image batching, normalization, resizing, and postprocessing
        self.transform = GeneralizedRCNNTransform(
            img_min_size, img_max_size, img_mean, img_std
        )

        # other params for training / inference
        self.center_sampling_radius = train_cfg["center_sampling_radius"]
        self.score_thresh = test_cfg["score_thresh"]
        self.nms_thresh = test_cfg["nms_thresh"]
        self.detections_per_img = test_cfg["detections_per_img"]
        self.topk_candidates = test_cfg["topk_candidates"]

        # maintain an EMA of #foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        self.loss_normalizer = 100
        self.loss_normalizer_momentum = 0.9

    """
    We will overwrite the train function. This allows us to always freeze
    all batchnorm layers in the backbone, as we won't have sufficient samples in
    each mini-batch to aggregate the bachnorm stats.
    """
    @staticmethod
    def freeze_bn(module):
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    def train(self, mode=True):
        self.training = mode
        for module in self.children():
            module.train(mode)
        # fix all bn ops, yet still allow the update of affine params
        if self.backbone_freeze_bn:
            self.apply(self.freeze_bn)
        return self

    """
    The behavior of the forward function changes depending on if the model is
    in training or evaluation mode.

    During training, the model expects both the input tensors
    (list of tensors within the range of [0, 1]), as well as a targets
    (list of dictionary), containing:
        - boxes (``FloatTensor[N, 4]``): the ground-truth boxes in
          ``[x1, y1, x2, y2]`` format, with ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
        - labels (Int64Tensor[N]): the class label for each ground-truth box
        - other keys such as image_id are not used here
    The model returns a Dict[Tensor] during training, containing the classification, regression
    and centerness losses, as well as a final loss as a summation of all three terms.

    During inference, the model requires only the input tensors, and returns the post-processed
    predictions as a List[Dict[Tensor]], one for each input image. The fields of the Dict are as
    follows:
        - boxes (``FloatTensor[N, 4]``): the predicted boxes in ``[x1, y1, x2, y2]`` format,
          with ``0 <= x1 < x2 <= W`` and ``0 <= y1 < y2 <= H``.
        - labels (Int64Tensor[N]): the predicted labels for each image
        - scores (Tensor[N]): the scores for each prediction

    See also the comments for compute_loss / inference.
    """

    def forward(self, images, targets):
        # sanity check
        if self.training:
            if targets is None:
                torch._assert(False, "targets should not be none when in training")
            else:
                for target in targets:
                    boxes = target["boxes"]
                    torch._assert(
                        isinstance(boxes, torch.Tensor),
                        "Expected target boxes to be of type Tensor.",
                    )
                    torch._assert(
                        len(boxes.shape) == 2 and boxes.shape[-1] == 4,
                        f"Expected target boxes of shape [N, 4], got {boxes.shape}.",
                    )

        # record the original image size, this is needed to decode the box outputs
        original_image_sizes = []
        for img in images:
            val = img.shape[-2:]
            original_image_sizes.append((val[0], val[1]))

        # transform the input
        images, targets = self.transform(images, targets)

        # get the features from the backbone
        # the result will be a dictionary {feature name : tensor}
        features = self.backbone(images.tensors)

        # send the features from the backbone into the FPN
        # the result is converted into a list of tensors (list length = #FPN levels)
        # this list stores features in increasing depth order, each of size N x C x H x W
        # (N: batch size, C: feature channel, H, W: height and width)
        fpn_features = self.fpn(features)
        fpn_features = list(fpn_features.values())

        # classification / regression heads
        cls_logits = self.cls_head(fpn_features)
        reg_outputs, ctr_logits = self.reg_head(fpn_features)

        # 2D points (corresponding to feature locations) of shape H x W x 2
        points, strides, reg_range = self.point_generator(fpn_features)

        # training / inference
        if self.training:
            # training: generate GT labels, and compute the loss
            losses = self.compute_loss(
                targets, points, strides, reg_range, cls_logits, reg_outputs, ctr_logits
            )
            # return loss during training
            return losses

        else:
            # inference: decode / postprocess the boxes
            detections = self.inference(
                points, strides, cls_logits, reg_outputs, ctr_logits, images.image_sizes
            )
            # rescale the boxes to the input image resolution
            detections = self.transform.postprocess(
                detections, images.image_sizes, original_image_sizes
            )
            # return detection results during inference
            return detections

    """
    Help function to compute loss targets
    """
    @torch.no_grad()
    def compute_targets(self, targets, points, strides, reg_range):
        # permute the points, so that the distance to boxes are easier to compute
        # FT x [H x W x 2] -> FT x [2 x H x W] -> FT x [2 x HW] in (y, x)
        points = [pts.permute(2, 0, 1).reshape(2, -1) for pts in points]
        all_cls_targets, all_reg_targets, all_ctr_targets = [], [], []

        # loop over every image and compute the cls / reg / ctr targets
        for targets_per_img in targets:
            # #box x 4 -> 4 x #box in the format of (x1, y1, x2, y2)
            bboxes = targets_per_img["boxes"].permute(1, 0)
            labels = targets_per_img["labels"]
            if labels.numel() == 0:
                num_points = sum(pts.shape[-1] for pts in points)

                all_cls_targets.append(
                    labels.new_full((num_points,), self.num_classes)
                )
                all_reg_targets.append(bboxes.new_zeros((num_points, 4)))
                all_ctr_targets.append(bboxes.new_zeros((num_points, 1)))
                continue

            # center (x, y) of the boxes
            ctr_bboxes_x = 0.5 * (bboxes[0, :] + bboxes[2, :])
            ctr_bboxes_y = 0.5 * (bboxes[1, :] + bboxes[3, :])
            area_boxes = (bboxes[2, :] - bboxes[0, :]) * (bboxes[3, :] - bboxes[1, :])

            cls_targets_list, reg_targets_list, ctr_targets_list = [], [], []

            # loop over all pyramid level.
            # This is clearer implementation albeit a bit less efficient
            for pts_per_level, stride, r_range in zip(points, strides, reg_range):
                num_pts = pts_per_level.shape[-1]
                # #pts (HW) x #box
                # left: x - x1; right: x2 - x; top: y - y1; bottom: y2 - y
                l = pts_per_level[1, :, None] - bboxes[None, 0, :]
                r = bboxes[None, 2, :] - pts_per_level[1, :, None]
                t = pts_per_level[0, :, None] - bboxes[None, 1, :]
                b = bboxes[None, 3, :] - pts_per_level[0, :, None]
                # #pts x #box x 4 (l, t, r, b)
                reg_targets = torch.stack([l, t, r, b], dim=-1)
                # #pts x #box (bool) if the point lies in a foreground box
                in_gt_box = reg_targets.min(-1)[0] > 0

                # center sampling
                ctr_dist_x = (pts_per_level[1, :, None] - ctr_bboxes_x[None, :]).abs_()
                ctr_dist_y = (pts_per_level[0, :, None] - ctr_bboxes_y[None, :]).abs_()
                # #pts x #box (bool) if the point lies around the center of a box
                in_gt_ctr = torch.logical_and(
                    ctr_dist_x <= self.center_sampling_radius * stride,
                    ctr_dist_y <= self.center_sampling_radius * stride,
                )

                # regression range
                max_reg_dist = reg_targets.max(-1)[0]
                # #pts x #box (bool) if the point lies around the center of a box
                in_reg_range = torch.logical_and(
                    max_reg_dist >= r_range[0],
                    max_reg_dist <= r_range[1]
                )

                # find the positive points as the box with smallest area
                pos_mask = torch.logical_and(
                    torch.logical_and(in_gt_box, in_gt_ctr),
                    in_reg_range
                )
                # this will make a deep copy of area_boxes -> #pts x #box
                sim_score = area_boxes[None, :].repeat(num_pts, 1)
                sim_score.masked_fill_(pos_mask==0, float('inf'))
                min_score, min_score_inds = sim_score.min(dim=1)

                # cls targets (#pts x 1)
                cls_targets = labels[min_score_inds]
                # set unmatched points as BG
                # FG: 0 - num_classes -1; BG: num_classes
                cls_targets.masked_fill_(
                    min_score==float('inf'),
                    float(self.num_classes)
                )[:, None]
                # reg targets (#pts x 4); l,t,r,b: normalized by feature stride
                reg_targets = reg_targets[range(num_pts), min_score_inds]
                reg_targets /= stride
                # ctr targets (#pts x 1); computed from reg targets
                ctr_targets = torch.sqrt(
                    (
                        torch.minimum(reg_targets[:,0], reg_targets[:, 2])
                        * torch.minimum(reg_targets[:,1], reg_targets[:, 3])
                    ) / (
                        torch.maximum(reg_targets[:,0], reg_targets[:, 2])
                        * torch.maximum(reg_targets[:,1], reg_targets[:, 3])
                    ).clamp_(min=1e-3)
                )[:, None]

                cls_targets_list.append(cls_targets)
                reg_targets_list.append(reg_targets)
                ctr_targets_list.append(ctr_targets)

            # targets per image (FT H W, C)
            all_cls_targets.append(torch.cat(cls_targets_list))
            all_reg_targets.append(torch.cat(reg_targets_list))
            all_ctr_targets.append(torch.cat(ctr_targets_list))

        # all targets (N FT H W, [C])
        all_cls_targets = torch.cat(all_cls_targets)
        all_reg_targets = torch.cat(all_reg_targets)
        all_ctr_targets = torch.cat(all_ctr_targets)

        return all_cls_targets, all_reg_targets, all_ctr_targets

    """
    Fill in the missing code here. This is probably the most tricky part
    in this assignment. Here you will need to compute the object label for each point
    within the feature pyramid. If a point lies around the center of a foreground object
    (as controlled by self.center_sampling_radius), its regression and center-ness
    targets will also need to be computed.

    Further, three loss terms will be attached to compare the model outputs to the
    desired targets (that you have computed), including
    (1) classification (using sigmoid focal for all points)
    (2) regression loss (using GIoU and only on foreground points)
    (3) center-ness loss (using binary cross entropy and only on foreground points)

    Some of the implementation details that might not be obvious
    * The output regression targets are divided by the feature stride (Eq 1 in the paper)
    * All losses are normalized by the number of positive points (Eq 2 in the paper)

    The output must be a dictionary including the loss values
    {
        "cls_loss": Tensor (1)
        "reg_loss": Tensor (1)
        "ctr_loss": Tensor (1)
        "final_loss": Tensor (1)
    }
    where the final_loss is a sum of the three losses and will be used for training.
    """

    def compute_loss(
        self, targets, points, strides, reg_range, cls_logits, reg_outputs, ctr_logits
    ):
        # compute classificaiton / regression / centerness targets
        cls_targets, reg_targets, ctr_targets = self.compute_targets(
            targets, points, strides, reg_range
        )

        # permute the outputs of the network FT x [N x C x H x W] -> N FT H W x C
        # permute all outputs into FT x [N x HW x C]
        num_images = cls_logits[0].shape[0]
        cls_logits = [x.permute(0, 2, 3, 1).reshape(num_images, -1, self.num_classes) for x in cls_logits]
        reg_outputs = [x.permute(0, 2, 3, 1).reshape(num_images, -1, 4) for x in reg_outputs]
        ctr_logits = [x.permute(0, 2, 3, 1).reshape(num_images, -1, 1) for x in ctr_logits]

        # concatenate along HW -> N x FT H W x C -> N FT H W x C
        cls_logits = torch.cat(cls_logits, dim=1).reshape(-1, self.num_classes)
        reg_outputs = torch.cat(reg_outputs, dim=1).reshape(-1, 4)
        ctr_logits = torch.cat(ctr_logits, dim=1).reshape(-1, 1)

        # update the loss normalizer
        pos_mask = torch.logical_and(
            cls_targets>=0,
            cls_targets!=self.num_classes
        ).squeeze(-1)
        num_pos = pos_mask.sum().item()
        self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
            1 - self.loss_normalizer_momentum
        ) * max(num_pos, 1)

        # classification loss: focal
        cls_targets = F.one_hot(
            cls_targets.squeeze(-1),
            num_classes=self.num_classes + 1
        )[:, :-1]
        cls_loss = sigmoid_focal_loss(
            cls_logits, cls_targets, reduction="sum"
        ) / self.loss_normalizer

        # regression loss: giou
        # convert from ltrb to xyxy by recentering every box at (0, 0)
        reg_outputs[:, :2] *= -1
        reg_targets[:, :2] *= -1
        reg_loss = giou_loss(
            reg_outputs[pos_mask], reg_targets[pos_mask], reduction="sum"
        ) / self.loss_normalizer

        # centerness loss: binary cross entropy
        ctr_loss = F.binary_cross_entropy_with_logits(
            ctr_logits[pos_mask], ctr_targets[pos_mask], reduction="sum"
        ) / self.loss_normalizer

        # return a dict of losses
        final_loss = cls_loss + reg_loss + ctr_loss

        return {"cls_loss"   : cls_loss,
                "reg_loss"   : reg_loss,
                "ctr_loss"   : ctr_loss,
                "final_loss" : final_loss}

    """
    Fill in the missing code here. The inference is also a bit involved. It is
    much easier to think about the inference on a single image
    (a) Loop over every pyramid level
        (1) compute the object scores
        (2) filter out boxes with object scores (self.score_thresh)
        (3) select the top K boxes (self.topk_candidates)
        (4) decode the boxes
        (5) clip boxes outside of the image boundaries (due to padding) / remove small boxes
    (b) Collect all candidate boxes across all pyramid levels
    (c) Run non-maximum suppression to remove any duplicated boxes
    (d) keep the top K boxes after NMS (self.detections_per_img)

    Some of the implementation details that might not be obvious
    * As the output regression target is divided by the feature stride during training,
    you will have to multiply the regression outputs by the stride at inference time.
    * Most of the detectors will allow two overlapping boxes from different categories
    (e.g., one from "shirt", the other from "person"). That means that
        (a) one can decode two same boxes of different categories from one location;
        (b) NMS is only performed within each category.
    * Regression range is not used, as the range is not enforced during inference.
    * image_shapes is needed to remove boxes outside of the images.
    * Output labels should be offseted by +1 to compensate for the input label transform

    The output must be a list of dictionary items (one for each image) following
    [
        {
            "boxes": Tensor (N x 4) with each row in (x1, y1, x2, y2)
            "scores": Tensor (N, )
            "labels": Tensor (N, )
        },
    ]
    """

    def inference(
        self, points, strides, cls_logits, reg_outputs, ctr_logits, image_shapes
    ):
        # FT x [H x W x 2] -> FT x [H W x 2]
        points = [pts.reshape(-1, 2) for pts in points]
        num_images = len(image_shapes)
        detections = []

        # permute all outputs into N x HW x C
        cls_logits = [x.permute(0, 2, 3, 1).reshape(num_images, -1, self.num_classes) for x in cls_logits]
        reg_outputs = [x.permute(0, 2, 3, 1).reshape(num_images, -1, 4) for x in reg_outputs]
        ctr_logits = [x.permute(0, 2, 3, 1).reshape(num_images, -1, 1) for x in ctr_logits]

        # loop over every image
        for idx in range(num_images):
            # FT x [N, HW, C] - > FT x [HW, C]
            cls_logits_per_img = [x[idx] for x in cls_logits]
            reg_outputs_per_img = [x[idx] for x in reg_outputs]
            ctr_logits_per_img = [x[idx] for x in ctr_logits]
            im_h, im_w = image_shapes[idx]

            image_boxes = []
            image_scores = []
            image_labels = []

            # loop over each pyramid level
            for cls_per_level, reg_per_level, ctr_per_level, stride_per_level, pts_per_level in zip(
                cls_logits_per_img, reg_outputs_per_img, ctr_logits_per_img, strides, points
            ):
                # compute the final scores
                scores = torch.sqrt(
                    torch.sigmoid(cls_per_level) * torch.sigmoid(ctr_per_level)
                ).flatten()

                # filter out the boxes with low score
                keep_idxs = scores > self.score_thresh
                scores = scores[keep_idxs]
                topk_idxs = torch.where(keep_idxs)[0]

                # keep only topk scoring boxes
                num_topk = min(self.topk_candidates, topk_idxs.size(0))
                scores, idxs = scores.topk(num_topk)
                topk_idxs = topk_idxs[idxs]

                # back track the point / predicted label
                pt_idxs = torch.div(
                    topk_idxs,
                    self.num_classes,
                    rounding_mode="floor"
                )
                labels = torch.fmod(topk_idxs, self.num_classes)

                # decode the results N x 4 (xyxy) and clip into image size
                # output format (l, t, r, b)
                pred_offsets = reg_per_level[pt_idxs] * stride_per_level
                # point format (y, x)
                pts = pts_per_level[pt_idxs]
                x1 = (pts[:, 1] - pred_offsets[:, 0]).clamp_(min=0, max=im_w-1)
                y1 = (pts[:, 0] - pred_offsets[:, 1]).clamp_(min=0, max=im_h-1)
                x2 = (pts[:, 1] + pred_offsets[:, 2]).clamp_(min=0, max=im_w-1)
                y2 = (pts[:, 0] + pred_offsets[:, 3]).clamp_(min=0, max=im_h-1)
                boxes = torch.stack([x1, y1, x2, y2], dim=-1)
                # also remove boxes that are too small
                keep_idxs2 = ((x2 - x1) * (y2 - y1)) > 1.0

                image_boxes.append(boxes[keep_idxs2])
                image_scores.append(scores[keep_idxs2])
                image_labels.append(labels[keep_idxs2])

            # concatenate all results
            image_boxes = torch.cat(image_boxes, dim=0)
            image_scores = torch.cat(image_scores, dim=0)
            image_labels = torch.cat(image_labels, dim=0)

            # non-maximum suppression
            keep = batched_nms(image_boxes, image_scores, image_labels, self.nms_thresh)
            keep = keep[: self.detections_per_img]

            # offset the labels for evaluation
            detections.append(
                {
                    "boxes": image_boxes[keep],
                    "scores": image_scores[keep],
                    "labels": image_labels[keep] + 1,
                }
            )

        return detections