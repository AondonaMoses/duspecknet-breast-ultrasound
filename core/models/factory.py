import importlib

import torch.nn as nn


def build_model(cfg, num_classes, weights_dir=None, pretrained=None):
    module = importlib.import_module(f"{cfg['model']['package']}.model")
    return module.build_model(cfg, num_classes, weights_dir=weights_dir, pretrained=pretrained)


def class_logits(output):
    if isinstance(output, dict):
        return output["cls_logits"]
    if isinstance(output, (tuple, list)):
        return output[-1]
    return output


def seg_logits(output):
    if isinstance(output, dict):
        return output.get("seg_logits")
    if isinstance(output, (tuple, list)) and len(output) > 1:
        return output[0]
    return None


def enable_mc_dropout(model):
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, nn.modules.dropout._DropoutNd):
            m.train()
            n += 1
    return n
