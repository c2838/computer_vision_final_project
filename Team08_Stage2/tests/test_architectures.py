"""Behavioral checks for the two Stage 2 architectures (no weight downloads)."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import model as models

torch.set_num_threads(2)


class ArchitectureTests(unittest.TestCase):
    def resnet(self, strategy):
        self.assertIn('ResNet18', getattr(models, 'ARCHITECTURES', ()),
                      'Stage 2 must expose ResNet18 architecture support')
        return models.build_model(strategy, pretrained=False, architecture='ResNet18')

    def test_resnet_has_six_class_logits(self):
        net = self.resnet('full_finetuning').eval()
        with torch.no_grad():
            self.assertEqual(tuple(net(torch.randn(2, 3, 64, 64)).shape), (2, 6))

    def test_feature_extraction_preserves_entire_backbone_and_bn_buffers(self):
        net = self.resnet('feature_extraction')
        before = {k: v.clone() for k, v in net.state_dict().items()}
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 3078)
        models.set_training_mode(net, 'feature_extraction')
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.0003)
        torch.nn.functional.cross_entropy(net(torch.randn(2, 3, 64, 64)), torch.tensor([0, 1])).backward()
        opt.step()
        for key, value in net.state_dict().items():
            if not key.startswith('fc.'):
                self.assertTrue(torch.equal(before[key], value), key)
        self.assertFalse(torch.equal(before['fc.weight'], net.fc.weight))

    def test_full_finetuning_updates_backbone_and_head(self):
        net = self.resnet('full_finetuning')
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        before = net.conv1.weight.detach().clone()
        head_before = net.fc.weight.detach().clone()
        models.set_training_mode(net, 'full_finetuning')
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
        torch.nn.functional.cross_entropy(net(torch.randn(2, 3, 64, 64)), torch.tensor([0, 1])).backward()
        opt.step()
        self.assertFalse(torch.equal(before, net.conv1.weight))
        self.assertFalse(torch.equal(head_before, net.fc.weight))

    def test_legacy_default_remains_densenet(self):
        net = models.build_model('feature_extraction', pretrained=False)
        self.assertEqual(net.classifier.out_features, 6)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 6150)
        models.set_training_mode(net, 'feature_extraction')
        self.assertFalse(net.features.training)
        self.assertTrue(net.classifier.training)


if __name__ == '__main__':
    unittest.main()
