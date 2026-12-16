import argparse
import os
import sys
import tempfile
import types
import unittest

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if "torch.utils.tensorboard" not in sys.modules:
    tensorboard = types.ModuleType("torch.utils.tensorboard")

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

    tensorboard.SummaryWriter = _SummaryWriter
    sys.modules["torch.utils.tensorboard"] = tensorboard

import config
import inference
import test as test_module
import train
import utils


class _TinyNet(nn.Module):
    def __init__(self, fill=0.0):
        super().__init__()
        self.linear = nn.Linear(4, 3)
        with torch.no_grad():
            self.linear.weight.fill_(fill)
            self.linear.bias.fill_(fill)

    def forward(self, x):
        return self.linear(x)


class _Prefetcher:
    def __init__(self, batch=None):
        self.batch = batch
        self.done = False

    def __len__(self):
        return 1 if self.batch is not None else 0

    def reset(self):
        self.done = False

    def next(self):
        if self.batch is None or self.done:
            return None
        self.done = True
        return self.batch


class _Writer:
    def __init__(self, *args, **kwargs):
        self.scalars = []

    def add_scalar(self, *args, **kwargs):
        self.scalars.append((args, kwargs))


class RegressionTests(unittest.TestCase):
    _CONFIG_KEYS = (
        "device", "model_arch_name", "model_num_classes", "model_ema_decay",
        "pretrained_model_weights_path", "resume", "epochs", "exp_name",
        "loss_label_smoothing", "loss_aux3_weights", "loss_aux2_weights", "loss_aux1_weights",
        "model_lr", "model_momentum", "model_weight_decay",
        "lr_scheduler_T_0", "lr_scheduler_T_mult", "lr_scheduler_eta_min",
        "train_print_frequency",
    )

    def setUp(self):
        torch.manual_seed(0)
        self._saved = {k: getattr(config, k) for k in self._CONFIG_KEYS if hasattr(config, k)}
        self._missing = [k for k in self._CONFIG_KEYS if not hasattr(config, k)]
        config.device = torch.device("cpu")
        config.model_arch_name = "resnet18"
        config.model_num_classes = 5
        config.model_ema_decay = 0.999

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(config, k, v)
        for k in self._missing:
            if hasattr(config, k):
                delattr(config, k)

    def test_model_output_and_loss_shapes(self):
        model, ema_model = train.build_model()
        model.train()
        images = torch.randn(2, 3, 224, 224)
        target = torch.tensor([0, 1])
        output = model(images)
        self.assertEqual(tuple(output.shape), (2, 5))
        loss = train.define_loss()(output, target)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_load_ema_prefers_ema_weights_and_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            ema_path = os.path.join(tmp, "ema.pth.tar")
            torch.save({"state_dict": _TinyNet(1.0).state_dict(),
                        "ema_state_dict": AveragedModel(_TinyNet(2.0)).state_dict()}, ema_path)

            model = _TinyNet(0.0)
            utils.load_state_dict(model, ema_path, load_mode="ema")
            self.assertTrue(torch.allclose(model.linear.weight, torch.full_like(model.linear.weight, 2.0)))
            self.assertTrue(torch.allclose(model.linear.bias, torch.full_like(model.linear.bias, 2.0)))

            model = _TinyNet(0.0)
            utils.load_state_dict(model, ema_path)
            self.assertTrue(torch.allclose(model.linear.weight, torch.full_like(model.linear.weight, 1.0)))

            old_path = os.path.join(tmp, "old.pth.tar")
            torch.save({"state_dict": _TinyNet(3.0).state_dict()}, old_path)
            model = _TinyNet(0.0)
            utils.load_state_dict(model, old_path, load_mode="ema")
            self.assertTrue(torch.allclose(model.linear.weight, torch.full_like(model.linear.weight, 3.0)))

    def test_resume_restores_epoch_optimizer_scheduler_and_ema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "resume.pth.tar")
            model = _TinyNet(1.0)
            ema_model = AveragedModel(_TinyNet(2.0))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2, T_mult=1, eta_min=0.01)
            optimizer.zero_grad()
            model.linear.weight.grad = torch.ones_like(model.linear.weight)
            optimizer.step()
            scheduler.step()
            saved_lr = optimizer.param_groups[0]["lr"]
            torch.save({"epoch": 7, "best_acc1": 88.5, "state_dict": model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()}, path)

            new_model = _TinyNet(0.0)
            new_ema = AveragedModel(_TinyNet(0.0))
            new_optimizer = torch.optim.SGD(new_model.parameters(), lr=0.1, momentum=0.9)
            new_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(new_optimizer, T_0=2, T_mult=1, eta_min=0.01)
            result = utils.load_state_dict(new_model, path, new_ema, 0, 0.0, new_optimizer, new_scheduler, "resume")
            self.assertEqual(result[2], 7)
            self.assertEqual(result[3], 88.5)
            self.assertAlmostEqual(new_optimizer.param_groups[0]["lr"], saved_lr)
            self.assertTrue(torch.allclose(new_model.linear.weight, model.linear.weight))
            self.assertTrue(torch.allclose(new_ema.module.linear.weight, ema_model.module.linear.weight))
            self.assertEqual(new_scheduler.state_dict(), scheduler.state_dict())

    def test_main_resume_uses_config_resume_and_skips_pretrained(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "resume.pth.tar")
            source_model = _TinyNet(1.0)
            source_ema = AveragedModel(_TinyNet(2.0))
            optimizer = torch.optim.SGD(source_model.parameters(), lr=config.model_lr,
                                        momentum=config.model_momentum, weight_decay=config.model_weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, config.lr_scheduler_T_0, config.lr_scheduler_T_mult, config.lr_scheduler_eta_min)
            torch.save({"epoch": 3, "best_acc1": 77.0, "state_dict": source_model.state_dict(),
                        "ema_state_dict": source_ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()}, ckpt)

            saved = (train.load_dataset, train.build_model, train.make_directory,
                     train.SummaryWriter, train.load_state_dict)
            calls = []
            original_load = train.load_state_dict

            def recording_load(*args, **kwargs):
                result = original_load(*args, **kwargs)
                calls.append((args, kwargs, result))
                return result

            try:
                train.load_dataset = lambda: (None, None)
                train.build_model = lambda: (_TinyNet(0.0), AveragedModel(_TinyNet(0.0)))
                train.make_directory = lambda path: None
                train.SummaryWriter = _Writer
                train.load_state_dict = recording_load
                old_epochs, old_resume, old_pretrained = config.epochs, config.resume, config.pretrained_model_weights_path
                config.epochs = 3
                config.resume = ckpt
                config.pretrained_model_weights_path = os.path.join(tmp, "missing_pretrained.pth.tar")
                try:
                    train.main()
                finally:
                    config.epochs, config.resume, config.pretrained_model_weights_path = old_epochs, old_resume, old_pretrained
            finally:
                (train.load_dataset, train.build_model, train.make_directory,
                 train.SummaryWriter, train.load_state_dict) = saved

            self.assertEqual(len(calls), 1)
            args, kwargs, result = calls[0]
            self.assertEqual(args[1], ckpt)
            load_mode = args[7] if len(args) > 7 else kwargs.get("load_mode")
            self.assertEqual(load_mode, "resume")
            self.assertEqual(result[2], 3)
            self.assertEqual(result[3], 77.0)

    def test_test_script_requests_ema_weights(self):
        model = _TinyNet(0.0)
        calls = []
        saved = (test_module.build_model, test_module.load_state_dict, test_module.load_dataset)
        had_weights = hasattr(config, "model_weights_path")
        old_weights = getattr(config, "model_weights_path", None)

        def fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return (args[0], None, None, None, None, None)

        try:
            test_module.build_model = lambda: model
            test_module.load_state_dict = fake_load
            test_module.load_dataset = lambda: _Prefetcher(None)
            config.model_weights_path = "./weights.pth.tar"
            test_module.main()
        finally:
            test_module.build_model, test_module.load_state_dict, test_module.load_dataset = saved
            if had_weights:
                config.model_weights_path = old_weights
            elif hasattr(config, "model_weights_path"):
                delattr(config, "model_weights_path")

        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args[1], "./weights.pth.tar")
        self.assertEqual(kwargs.get("load_mode"), "ema")

    def test_inference_script_requests_ema_weights(self):
        model = nn.Linear(4, 5)
        calls = []
        names = ("load_class_label", "choice_device", "build_model", "load_state_dict", "preprocess_image")
        saved = {name: getattr(inference, name) for name in names}
        had_args = hasattr(inference, "args")
        old_args = getattr(inference, "args", None)

        def fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return (args[0], None, None, None, None, None)

        try:
            inference.load_class_label = lambda *a: ["c%d" % i for i in range(5)]
            inference.choice_device = lambda device_type: torch.device("cpu")
            inference.build_model = lambda *a: model
            inference.load_state_dict = fake_load
            inference.preprocess_image = lambda *a: torch.zeros(1, 4)
            inference.args = argparse.Namespace(
                class_label_file="labels.txt", model_num_classes=5, device_type="cpu",
                model_arch_name="dummy", model_weights_path="./weights.pth.tar",
                image_path="image.jpg", image_size=224)
            inference.main()
        finally:
            for name, value in saved.items():
                setattr(inference, name, value)
            if had_args:
                inference.args = old_args
            elif hasattr(inference, "args"):
                delattr(inference, "args")

        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args[1], "./weights.pth.tar")
        self.assertEqual(kwargs.get("load_mode"), "ema")


if __name__ == "__main__":
    unittest.main()
