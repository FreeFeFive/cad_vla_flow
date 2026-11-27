"""R21 model plus real strict compiler / FreeCAD environment for online RL."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from cad_vla_flow.online_rl_core import execution_reward, detached_tree, atomic_json, online_execution_report
from cad_vla_flow.online_rl_policy import observation, configure_actor, sample_action, actor_regression_loss


class OnlineRuntime:
    def __init__(self, config, payload, settings, device, freecad):
        # Import production dependencies only for an actual server run.
        from cad_vla_flow import rollout_profile as rp
        from cad_vla_flow import train
        from cad_vla_flow.smoke_subset import validate_subset
        from cad_vla_flow.dataset_contract import build_dataset_contract_set, assert_dataset_contract_set
        from cad_vla_flow.dense1088_contract import assert_dense1088_checkpoint
        self.rp, self.config, self.settings = rp, config, settings
        self.device = torch.device(device)
        self.autocast = self.device.type == "cuda"
        if self.autocast and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("online RL requires the requested CUDA/bf16 device; no CPU fallback")
        self.allowed = rp.configured_profile_curve_types(config)
        self.executor = rp.CompiledProfileFreeCADExecutor(freecad_cmd=freecad, timeout=settings.freecad_timeout,
            tessellation_tolerance=float(config.get("inference", {}).get("tessellation_tolerance", .2)),
            point_sample_count=int(config.get("inference", {}).get("executor_point_sample_count", 4096)),
            allowed_curve_types=self.allowed)
        if not self.executor.available():
            raise FileNotFoundError(f"real FreeCAD executor unavailable: {freecad}")
        rp._validate_checkpoint_schema(payload)
        assert_dense1088_checkpoint(payload, config["model"])
        if payload["model_config"] != config["model"]:
            raise ValueError("online source/runtime model configuration differs")
        rp._validate_checkpoint_profile_normalization(payload)
        rp._validate_checkpoint_cad_length_quantization(payload)
        rp._validate_checkpoint_profile_capacity(payload, config)
        if payload.get("profile_curve_replacement") != rp.configured_curve_replacement(config).to_dict():
            raise ValueError("online curve replacement contract changed")
        # This release deliberately starts from the bounded Hotfix1 smoke
        # source. It never traverses a full train/val/test dataset.
        admission = validate_subset(config)
        if payload.get("dataset_admission") != admission:
            raise ValueError("source checkpoint selected admission differs")
        data = config["data"]
        if data.get("test_manifest"):
            raise ValueError("online smoke must not load the test set")
        contracts = build_dataset_contract_set(Path(data["train_manifest"]), Path(data["val_manifest"]), require_profile_assets=True)
        assert_dataset_contract_set(payload.get("dataset_contracts"), contracts)
        self.vocab = rp.FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
        self.fsq = rp._configured_ordered_fsq(config)
        self.parameter_contract = rp._configured_parameter_execution_contract(config, self.vocab, self.fsq)
        space = rp.ActionSpace(**payload["action_space"])
        rp._validate_checkpoint_causal_contracts(payload, action_space=space, distance_fsq=self.fsq,
            parameter_execution_contract=self.parameter_contract,
            profile_geometry_fsq_config=config["model"]["profile_flow"]["geometry_fsq"])
        self.datasets = {split:train._dataset(Path(data[split+"_manifest"]), self.vocab, data, self.fsq,
            self.parameter_contract, training=split=="train") for split in ("train", "val")}
        if not all(len(dataset) for dataset in self.datasets.values()):
            raise ValueError("online train/val task pools must be non-empty")
        self.model = rp.CADFlowMatchingSmokeModel(config["model"], space).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.prepare_for_execution(self.device)
        self.actor_parameters = configure_actor(self.model)
        self.thresholds = rp._success_thresholds(config)
        self.compiler = rp.StrictProfileCompiler(rp.ProfileCompilerConfig(allowed_curve_types=tuple(sorted(self.allowed)),
            profile_geometry_fsq_contract_sha256=payload["profile_geometry_fsq_contract_sha256"]))
        self.template = {key:value for key,value in payload.items() if key not in {
            "model", "optimizer", "online_actor_optimizer", "online_value_optimizer", "online_value",
            "online_q_optimizer", "online_q", "online_rng"}}

    def pool_size(self, split):
        return len(self.datasets[split])

    def load_task(self, split, index):
        item = self.datasets[split][index]
        # The tensorized dataset intentionally keeps labels out of the model
        # observation.  Online reward still needs a compact copy of the GT
        # prefix, so read it from the original manifest row here rather than
        # expecting target_action to survive dataset collation.
        raw_row = self.datasets[split].base.rows[index]
        batch = self.rp._move(self.rp.flow_matching_collate([item]), self.device)
        obs = observation(batch)
        scale = self.rp.shared_profile_normalization_scale(item)
        operation_target = item.get("operation_target")
        pointer_target = item.get("pointer_target")
        pointer_positive = item.get("pointer_positive_mask")
        return dict(item=item, observation=obs, scale=float(scale), split=split, row=index,
            sample_id=str(item.get("sample_id", item.get("transition_id", index))),
            # Keep only compact GT metadata needed for module credit; labels
            # never enter observation/model inputs.
            target_action=copy.deepcopy(raw_row.get("target_action")),
            macro_action=copy.deepcopy(raw_row.get("macro_action")),
            gt_operation_id=(int(operation_target.item())
                if isinstance(operation_target, torch.Tensor) else None),
            gt_pointer_id=(int(pointer_target.item())
                if isinstance(pointer_target, torch.Tensor) else None),
            gt_pointer_positive_mask=(pointer_positive.detach().cpu().tolist()
                if isinstance(pointer_positive, torch.Tensor) else None),
            signed_distance_mm=item.get("signed_distance_mm"))

    def feature(self, task):
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
            return self.model.encode_geometry(task["observation"], include_next=False)["memory"][:,0].detach().float()

    def actor_loss(self, task, trace):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
            return actor_regression_loss(self.model, task["observation"], trace, self.settings)

    def collect(self, task, seed, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        item, obs, scale = task["item"], task["observation"], task["scale"]
        trace = {}
        record = dict(seed=seed, split=task["split"], row=task["row"], sample_id=task["sample_id"],
            stage="sampling_failed", reward_source="real_compiled_cad_execution", comparison_target="surrogate_next.step")
        def planes(skeleton):
            supports = self.rp._candidate_support_planes(skeleton, item["entities"])
            return self.rp._plane_tensor(supports, max_profiles=self.model.profile_flow.capacity.max_profiles,
                normalization_scale=scale, device=self.device)
        try:
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                action = sample_action(self.model, obs, self.settings, seed, scale, planes, trace)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ValueError, RuntimeError) as error:
            # Candidate-domain failures are recorded, never replaced with GT.
            message = str(error).lower()
            if any(word in message for word in ("cuda", "out of memory", "device-side", "shape", "size mismatch")):
                raise
            expected_sampling_failures = ("profile geometry rejection sampler found no valid candidate",
                "allowed_curve_types has no curve type compatible", "has no admissible ctmc token")
            if isinstance(error, RuntimeError) and not any(word in message for word in expected_sampling_failures):
                raise
            try:
                record["predicted_operation_id"] = int(trace["skeleton"].reshape(-1, 2)[0, 0].item())
                record["predicted_pointer_id"] = int(trace["skeleton"].reshape(-1, 2)[0, 1].item())
            except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                pass
            record["error"] = f"{type(error).__name__}: {error}"
        else:
            record["stage"] = "compile_failed"
            # Prefix IDs are recorded before compilation so a downstream
            # profile/compiler failure can still receive local credit.
            try:
                record["predicted_operation_id"] = int(trace["skeleton"].reshape(-1, 2)[0, 0].item())
                record["predicted_pointer_id"] = int(trace["skeleton"].reshape(-1, 2)[0, 1].item())
            except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                pass
            # Persist the FSQ coarse cell and bounded flow result for every
            # sampled candidate, including compile failures.  This makes it
            # possible to separate a wrong discrete bin from a residual-flow
            # error in the resulting audit, without feeding GT to the policy.
            try:
                distance = action["distance"]
                parameter = action["parameter"]
                code = int(parameter[0, 2].item())
                interval = distance["interval_features"][0].detach().float().cpu()
                coarse_mm = float(interval[0]) * float(scale)
                final_mm = float(distance["signed_distance_mm"][0, 0].item())
                gt_value = task.get("signed_distance_mm")
                if isinstance(gt_value, torch.Tensor):
                    gt_value = float(gt_value.reshape(-1)[0].item())
                elif gt_value is not None:
                    gt_value = float(gt_value)
                record["fsq_flow_diagnostics"] = dict(
                    fsq_bin=code,
                    interval_center_mm=coarse_mm,
                    interval_lower_ratio=float(interval[1]),
                    interval_upper_ratio=float(interval[2]),
                    residual_latent=float(distance["residual_latent"][0].reshape(-1)[0].item()),
                    residual_unit=float(distance["residual_unit"][0].reshape(-1)[0].item()),
                    coarse_distance_mm=coarse_mm,
                    final_distance_mm=final_mm,
                    coarse_error_mm=(None if gt_value is None else abs(coarse_mm-gt_value)),
                    final_error_mm=(None if gt_value is None else abs(final_mm-gt_value)),
                    gt_distance_mm=gt_value,
                )
            except (KeyError, IndexError, TypeError, ValueError, RuntimeError):
                pass
            try:
                compiled, action_ir, schema = self.compile_action(task, action)
            except ValueError as error:
                record["error"] = f"{type(error).__name__}: {error}"
            else:
                record.update(stage="executed", action_schema=schema.to_dict(), compiled_action=compiled.to_json())
                context = self.rp.ExecutionContext(current_step=Path(item["current_step_path"]),
                    goal_step=Path(item["next_step_path"]), current_point_path=Path(item["current_surface_path"]),
                    goal_point_path=Path(item["next_surface_path"]), output_root=output/"executor", entities=item["entities"],
                    metadata={"comparison_target":"surrogate_next.step", "online_reward":True})
                result = self.executor.execute(compiled, action_ir, context, candidate_id="candidate")
                record["execution"] = {**result.to_json(),
                    "executed":bool(result.executed), "solid_valid":bool(result.solid_valid),
                    "output_step":str(result.output_step) if result.output_step is not None else None,
                    "metrics":dict(result.metrics)}
        try:
            record["reward"], record["success"] = execution_reward(record, self.thresholds)
            record["reward_quality"] = "real_kernel_metrics"
        except RuntimeError as error:
            # A FreeCAD result can be geometrically present while the remote
            # evaluator fails to attach kernel metrics. Keep the candidate in
            # the batch as an explicitly unscored failure; never manufacture a
            # positive geometric reward and never abort the whole smoke run.
            if "lacks real kernel metrics" not in str(error):
                raise
            record["reward"] = -0.6
            record["success"] = False
            record["reward_quality"] = "missing_kernel_metrics"
            record["learning_mask"] = False
            record["error"] = f"{type(error).__name__}: {error}"
        if "learning_mask" not in record:
            record["learning_mask"] = True
        if "execution" in record:
            record["execution"] = online_execution_report(record["execution"])
        atomic_json(output/"result.json", record)
        return detached_tree(trace), record

    def compile_action(self, task, action):
        rp, scale, item = self.rp, task["scale"], task["item"]
        skeleton, parameter = action["skeleton"], action["parameter"]
        operation_id, pointer_id = map(int, skeleton[0].tolist())
        extent_id, direction_id, code = map(int, parameter[0].tolist())
        operation, extent = self.vocab.operations[operation_id], self.vocab.extent_types[extent_id]
        direction = rp.Direction(direction_id)
        entity = item["entities"][pointer_id]
        support = rp._candidate_support_planes(skeleton, item["entities"])[0]
        tensors = action["profile_tensors"]
        schema = rp.ProfileSchema.from_tensors({k:v[0].detach().cpu() for k,v in tensors.items()},
            normalization_scale=scale, support_plane=support,
            source={"generator":"r22_online_current_actor", "oracle":False})
        _, _, audit = rp._sparse_profile_geometry_audit(action["profile_diagnostics"],
            expected_contract_sha256=self.model.profile_flow.geometry_fsq.contract_sha256,
            expected_total_log_probability=float(action["profile_logp"][0]))
        provenance = rp._profile_geometry_fsq_provenance(profile_tensors=tensors, profile_schema=schema,
            profile_flow=self.model.profile_flow, sampling_diagnostics=action["profile_diagnostics"], sparse_audit=audit)
        distance = float(action["distance"]["signed_distance_mm"][0,0])
        compiled = self.compiler.compile_flow_action(schema, profile_geometry_fsq_provenance=provenance,
            cad_action=rp._cad_action(operation, extent, distance), action="extrude",
            referenced_entities=[str(entity["stable_id"])], diagnostics={"source":"r22_online", "primitive_fallback_used":False})
        proof = compiled.diagnostics.get("profile_geometry_fsq_provenance") or {}
        if proof.get("verified") is not True or not proof.get("binding_sha256"):
            raise ValueError("compiled candidate has no verified sampled-FSQ binding")
        executed_distance = float(compiled.cad_action["extent_one"]["distance"]["value"])
        interval = self.fsq.bin_for_code(code)
        action_ir = rp.CanonicalActionIR(action="extrude", dataset="fusion360", task="one_step_causal_profile_flow",
            enums={"operation":operation, "extent_type":extent, "direction":direction.label},
            pointers={"SUPPORT_FACE_REF":[rp.EntityReference(role="SUPPORT_FACE_REF", local_id=pointer_id,
                stable_id=str(entity["stable_id"]), entity_type=str(entity["entity_type"]))]},
            geometry=[rp.GeometryArgument(group="ORDERED_MAGNITUDE_FSQ", field="extrude.distance_one", code=code,
                coarse_value=interval.center_ratio*scale, refined_value=executed_distance, scale=scale,
                metadata={"schema":self.fsq.schema, "contract_sha256":self.fsq.contract_sha256,
                    "direction":direction.label, "lower_ratio":interval.lower_ratio, "upper_ratio":interval.upper_ratio,
                    "residual_unit":float(action["distance"]["residual_unit"][0,0]),
                    "residual_atanh":float(action["distance"]["residual_latent"][0,0]),
                    "authoritative_source":"compiled_int64_cad_ticks"})],
            policy_log_probability=float(action["discrete_logp"][0]),
            metadata={"profile_geometry_fsq_binding_sha256":proof["binding_sha256"],
                "log_probability_scope":"discrete_stages_only_not_used_as_PPO_ratio"})
        return compiled, action_ir, schema
