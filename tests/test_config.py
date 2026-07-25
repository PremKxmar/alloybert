"""Config validation is the cheapest place to catch a bad experiment."""

from __future__ import annotations

import textwrap

import pytest
import yaml

from alloybert.config import ConfigError, ExperimentConfig, from_dict, load_config, save_config


class TestDefaults:
    def test_defaults_describe_the_headline_experiment(self):
        config = ExperimentConfig()
        assert config.stage == "finetune"
        assert config.task_type == "classification"
        assert config.num_labels == 2
        assert config.optim.lr == pytest.approx(1e-5)

    def test_total_steps_derives_from_steps_per_epoch(self):
        config = ExperimentConfig(epochs=10)
        config.steps_per_epoch = 142
        assert config.total_training_steps == 1420

    def test_nested_defaults_are_not_shared_between_instances(self):
        first, second = ExperimentConfig(), ExperimentConfig()
        first.optim.lr = 5e-5
        assert second.optim.lr == pytest.approx(1e-5)


class TestValidation:
    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"stage": "distill"}, "stage must be"),
            ({"task_type": "ranking"}, "task_type must be"),
            ({"num_labels": 1}, "num_labels >= 2"),
            ({"epochs": 0}, "epochs must be"),
            ({"batch_size": 0}, "batch_size must be"),
            ({"dropout": 1.5}, "dropout must lie"),
        ],
    )
    def test_rejects_impossible_settings(self, overrides, message):
        with pytest.raises(ConfigError, match=message):
            ExperimentConfig(**overrides)

    def test_regression_may_use_a_single_output(self):
        config = ExperimentConfig(task_type="regression", num_labels=1)
        assert config.num_labels == 1

    def test_load_pretrained_requires_a_path(self):
        with pytest.raises(ConfigError, match="paths.pretrained is empty"):
            ExperimentConfig(load_pretrained=True)


class TestFromDict:
    def test_builds_nested_sections(self):
        config = from_dict({"epochs": 3, "optim": {"lr": 2e-5}, "paths": {"train_data": "a.pkl"}})
        assert config.epochs == 3
        assert config.optim.lr == pytest.approx(2e-5)
        assert config.paths.train_data == "a.pkl"

    def test_a_typo_at_the_top_level_is_an_error_not_a_silent_no_op(self):
        with pytest.raises(ConfigError, match="unknown config keys.*learning_rate"):
            from_dict({"learning_rate": 3e-5})

    def test_a_typo_inside_a_section_is_also_caught(self):
        with pytest.raises(ConfigError, match="unknown keys under 'optim'"):
            from_dict({"optim": {"learning_rate": 3e-5}})

    def test_empty_config_is_rejected(self):
        with pytest.raises(ConfigError, match="empty"):
            from_dict(None)

    def test_non_mapping_section_is_rejected(self):
        with pytest.raises(ConfigError, match="'optim' must be a mapping"):
            from_dict({"optim": [1, 2, 3]})


class TestYamlRoundTrip:
    def test_load_then_save_preserves_the_experiment(self, tmp_path):
        source = tmp_path / "experiment.yaml"
        source.write_text(
            textwrap.dedent(
                """
                stage: finetune
                task_type: classification
                epochs: 12
                batch_size: 8
                optim:
                  lr: 2.0e-5
                paths:
                  train_data: data/train.pkl
                  val_data: data/val.pkl
                """
            ).strip(),
            encoding="utf-8",
        )

        config = load_config(source)
        assert config.epochs == 12
        assert config.batch_size == 8

        destination = tmp_path / "copy.yaml"
        save_config(config, destination)
        reloaded = load_config(destination)
        assert reloaded.to_dict() == config.to_dict()

    def test_saved_config_omits_runtime_only_fields(self, tmp_path):
        config = ExperimentConfig()
        config.steps_per_epoch = 99
        path = tmp_path / "saved.yaml"
        save_config(config, path)
        assert "steps_per_epoch" not in yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_missing_file_names_the_path(self, tmp_path):
        with pytest.raises(ConfigError, match="config not found"):
            load_config(tmp_path / "nope.yaml")

    def test_error_message_includes_the_offending_file(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("epochs: 0", encoding="utf-8")
        with pytest.raises(ConfigError, match="bad.yaml"):
            load_config(path)


class TestShippedConfigs:
    @pytest.mark.parametrize(
        "name",
        ["configs/finetune_ys_cls.yaml", "configs/pretrain_mlm.yaml", "configs/eval.yaml"],
    )
    def test_every_committed_config_is_valid(self, name, repo_root):
        config = load_config(repo_root / name)
        assert config.seed == 42
