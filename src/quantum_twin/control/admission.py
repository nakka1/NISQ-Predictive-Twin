"""
quantum_twin/control/admission.py
=====================================

REAL implementation of the admission-control orchestrator (binary
HALT/PURIFY, isolated latency profiling, and Section 23's configured
-vs-measured latency fix) -- migrated here from root-level
orchestrator.py in the one-hundred-third addendum (TCC item 6), the
eighteenth module migrated after the eighty-fifth addendum's
lazy-loading fix. This is the exact `run_blind_baseline()`/
`run_intelligent()` logic every controller comparison throughout this
project (forty-sixth, seventy-third, and many other addenda) has
reused or reproduced -- migrating its own content directly is a
further, concrete test that the underlying is_useful/attempted
convention this project relies on stays correct across the migration boundary.

Root-level orchestrator.py is now the thin re-export (direction
reversed), kept so its seventeen pre-existing consumers
(run_multi_metric_scorecard.py, run_compare_dual_head.py,
run_compare_ou_vs_causal_v3.py, run_ablation_architecture_vs_loss.py,
tests/test_repeater_and_orchestrator.py,
tests/test_dual_head_causal_dataset.py, run_wdm_feature_ablation.py,
run_multiseed_comparison.py, run_experiment2.py,
run_experiment_wdm_hypothesis.py,
run_experiment_wdm_vs_privileged_dualhead.py,
run_experiment_controller_comparison.py,
run_controller_comparison_multiseed.py, run_experiment3.py,
run_multiseed_full.py, run_pareto_sweep.py, run_energy_analysis.py)
continue to work completely UNCHANGED, including two function-level
(deferred) imports inside tests/test_repeater_and_orchestrator.py. A
second sibling shim, quantum_twin/simulation/orchestrator.py (which
re-exports DigitalTwinOrchestrator under the simulation namespace too,
matching this class's dual admission-control/simulation-loop role),
was updated to import from THIS location instead of the reversed root
shim.

Original module docstring, preserved from the migrated source
(Portuguese):

DigitalTwinOrchestrator: laço de simulação do Gêmeo Digital, agora
alimentando o QuantumRepeaterNode com telemetria física real a cada passo
(update_telemetry / store_pair / record_purification_result), além de manter
o profiling de latência isolado já validado:

    - run_intelligent      : cronômetra ESTRITAMENTE o forward pass do EdgeLSTM.
    - run_blind_baseline    : NUNCA chama o modelo; latência forçada a 0.0.

MASTER AUDIT SECTION 23 FIX: run_intelligent previously used the measured
wall-clock tau_inf (via time.perf_counter()) DIRECTLY as the physical
latency driving quantum-memory decoherence (apply_latency_decay(tau_inf))
-- a real reproducibility bug (varies by machine load, CPU speed, background
processes; the exact anti-pattern Section 23 explicitly warns against: "Não
use diretamente time.perf_counter() como tempo físico do sistema"). Fixed
via the new deployment_latency_s parameter: when provided, the environment
uses this CONFIGURED, reproducible value for the physics, while the
measured tau_inf is still recorded separately (as measured_inference_latency_s
in the per-step log and avg_measured_inference_latency_s in the summary)
for honest benchmarking. Default (deployment_latency_s=None) preserves
the ORIGINAL behavior exactly (Section 27/28: don't silently change past
results) -- callers must opt in to the fix.
"""

import time

import torch
import torch.nn as nn

from quantum_twin.simulation.network import QuantumRepeaterNode


class DigitalTwinOrchestrator:
    """Orquestrador central do Gêmeo Digital do Repetidor Quântico."""

    def __init__(self, model: nn.Module, quantum_node: QuantumRepeaterNode,
                 threshold: float = 0.65, success_rate_cutoff: float = 0.5,
                 device: torch.device = None):
        self.model = model
        self.quantum_node = quantum_node
        self.threshold = threshold
        self.success_rate_cutoff = success_rate_cutoff
        self.device = device if device is not None else torch.device("cpu")
        self.log = []

    def run_intelligent(self, X_test: torch.Tensor, y_test: torch.Tensor,
                         raw_test_rows=None, deployment_latency_s: float = None) -> dict:
        """
        Laço de simulação com controle de admissão preditivo.

        raw_test_rows: DataFrame opcional com as linhas físicas cruas
        (telemetria completa) alinhadas ao conjunto de teste. Quando
        fornecido, o QuantumRepeaterNode é alimentado com telemetria real a
        cada passo (update_telemetry / store_pair / record_purification_result),
        mantendo o estado interno do Gêmeo Digital coerente com a simulação.

        deployment_latency_s: se fornecido (Seção 23 da auditoria), este
        valor CONFIGURADO -- não a medição bruta de time.perf_counter() --
        é o que efetivamente decai a memória quântica
        (apply_latency_decay), garantindo reprodutibilidade entre
        máquinas/execuções. A latência medida (tau_inf) continua sendo
        registrada separadamente para fins de benchmark honesto. Se None
        (padrão), preserva o comportamento ORIGINAL exatamente (usa
        tau_inf medido como a física, como antes desta correção).
        """
        assert self.model is not None, "run_intelligent requer um modelo treinado."
        self.model.eval()

        results = []
        useful_pairs = 0
        halted = 0
        total_forward_latency = 0.0
        total_steps = len(X_test)

        with torch.no_grad():
            for i in range(total_steps):
                x_sample = X_test[i:i + 1]
                true_fidelity = float(y_test[i].item())

                if raw_test_rows is not None:
                    self.quantum_node.update_telemetry(raw_test_rows.iloc[i].to_dict())

                # --- Profiling isolado: cronometra ESTRITAMENTE o forward pass ---
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred_tensor = self.model(x_sample)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                tau_inf = time.perf_counter() - t0
                # --- Fim da janela cronometrada (medição, apenas para benchmark) ---

                # Física real: usa a latência CONFIGURADA se fornecida
                # (reprodutível), senão preserva o comportamento antigo
                # (usa a medição bruta -- não recomendado, mantido por
                # retrocompatibilidade).
                physical_latency = deployment_latency_s if deployment_latency_s is not None else tau_inf

                pred_fidelity = float(pred_tensor.item())
                total_forward_latency += tau_inf

                self.quantum_node.store_pair(physical_latency)

                if pred_fidelity < self.threshold:
                    halted += 1
                    self.quantum_node.record_purification_result(attempted=False, succeeded=False, halted=True)
                    results.append({
                        "step": i, "action": "HALT_PURIFICATION",
                        "pred_fidelity": pred_fidelity, "true_fidelity": true_fidelity,
                        "latency_s": physical_latency, "measured_inference_latency_s": tau_inf,
                    })
                    continue

                aged_simulator = self.quantum_node.apply_latency_decay(physical_latency)
                success_rate, _counts = self.quantum_node.run_purification(simulator=aged_simulator)

                is_useful = (success_rate >= self.success_rate_cutoff) and (true_fidelity >= self.threshold)
                if is_useful:
                    useful_pairs += 1
                self.quantum_node.record_purification_result(attempted=True, succeeded=is_useful, halted=False)

                results.append({
                    "step": i, "action": "PURIFY",
                    "pred_fidelity": pred_fidelity, "true_fidelity": true_fidelity,
                    "latency_s": physical_latency, "measured_inference_latency_s": tau_inf,
                    "purification_success_rate": success_rate, "useful": is_useful,
                })

        self.log = results
        return {
            "mode": "intelligent",
            "total_steps": total_steps,
            "useful_pairs": useful_pairs,
            "halted": halted,
            "attempted": total_steps - halted,
            "avg_classical_latency_s": total_forward_latency / max(total_steps, 1),
            "avg_measured_inference_latency_s": total_forward_latency / max(total_steps, 1),
            "configured_deployment_latency_s": deployment_latency_s,
        }

    def run_blind_baseline(self, X_test: torch.Tensor, y_test: torch.Tensor,
                            raw_test_rows=None) -> dict:
        """
        Laço de simulação cega/reativa: admissão incondicional, latência
        clássica forçada a 0.0, e a rede neural NUNCA é chamada.
        """
        results = []
        useful_pairs = 0
        total_steps = len(X_test)
        forced_latency = 0.0

        for i in range(total_steps):
            true_fidelity = float(y_test[i].item())

            if raw_test_rows is not None:
                self.quantum_node.update_telemetry(raw_test_rows.iloc[i].to_dict())
            self.quantum_node.store_pair(forced_latency)

            aged_simulator = self.quantum_node.apply_latency_decay(forced_latency)
            success_rate, _counts = self.quantum_node.run_purification(simulator=aged_simulator)

            is_useful = (success_rate >= self.success_rate_cutoff) and (true_fidelity >= self.threshold)
            if is_useful:
                useful_pairs += 1
            self.quantum_node.record_purification_result(attempted=True, succeeded=is_useful, halted=False)

            results.append({
                "step": i, "action": "PURIFY_BLIND",
                "true_fidelity": true_fidelity, "latency_s": forced_latency,
                "purification_success_rate": success_rate, "useful": is_useful,
            })

        self.log = results
        return {
            "mode": "blind",
            "total_steps": total_steps,
            "useful_pairs": useful_pairs,
            "halted": 0,
            "attempted": total_steps,
            "avg_classical_latency_s": forced_latency,
        }
