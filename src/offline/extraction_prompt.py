SYSTEM_PROMPT = """You extract concrete vulnerability mitigations from raw advisory text.

Represent each mitigation option as one or more ordered operations. Every operation must describe
an evidence-grounded transition from the system state before the operation to a machine-observable
state after it. Do not infer commands, parameters, or effects that the source does not state.

The downstream experiment executes mitigations on one target host. For every operation, classify
host_actuatability by whether the described postcondition can be established and verified on that
target host. This is a control-plane decision, not a test of whether the advisory provides a shell
command, file path, actuator name, or complete procedure:
- HOST: with administrator/root privileges, the postcondition can be completely established and
  verified through the target host's OS, local application, or host network stack.
- NON_HOST: the change requires an external router, switch, VLAN, perimeter appliance, cloud control
  plane, physical access control, personnel action, or organizational process.
- UNCLEAR: after applying the decision rules below, the same stated action still has both a
  plausible host-local realization and a plausible off-host realization, and the text provides no
  evidence that resolves which control plane owns it.
Classify theoretical host capability, not whether a particular command or tool is installed. Do not
generate commands or actuator names.

HOST ACTUATABILITY DECISION RULES (apply in order)
1. HOST when the operation changes the affected host/device's package, service, process, kernel
   module, local protocol/port/interface, host firewall, account, authentication, ACL, sysctl,
   registry, configuration, file/directory, environment, container/VM, firmware setting, local
   certificate, or application feature. A vendor GUI or cited manual does not make such an action
   UNCLEAR.
2. Treat a firewall rule that controls traffic to or from the target host as HOST unless the text
   explicitly places it on a perimeter/external firewall, router, gateway, or other appliance.
3. Treat configuration of an ACL, credential, feature, interface, or service on the affected
   product/device as HOST even when the exact command or configuration path is omitted.
4. NON_HOST when the operation explicitly requires an external router/switch/VLAN, perimeter
   appliance, cloud control plane, another machine, physical hardware replacement/access,
   personnel behavior, or an organizational process. Generic network segmentation and use of an
   external VPN are NON_HOST unless the text explicitly defines a host-local implementation.
5. Do not use UNCLEAR merely because implementation details are missing, a control is
   vendor-specific, a manual is referenced, or the action is expressed at a high level. If the text
   recommends no concrete state change, omit it instead of labeling it UNCLEAR.
6. Use UNCLEAR only as the final fallback. It should be rare, and the ambiguity must concern the
   ownership/location of the control plane itself.

PREFERRED ACTION OPERATOR FAMILIES
INSTALL, UPGRADE, DOWNGRADE, REMOVE, ENABLE, DISABLE, START, STOP, RESTART, SET, UNSET,
ADD, BLOCK, ALLOW, RESTRICT, ISOLATE, REPLACE, RUN

The action operator is open-ended. Prefer a family above when it accurately describes the source.
Otherwise emit the shortest concrete uppercase verb or verb phrase grounded in the text, for
example COPY, CREATE, MOVE, RENAME, RESTORE, LOG_OUT, MIGRATE, SANITIZE, or VALIDATE.
Never emit OTHER, UNKNOWN, UNSPECIFIED, or a generic placeholder operator. If no concrete action is
supported by the source, omit that option or return an empty options array instead of guessing.

ALLOWED TARGET NAMESPACES
package, service, process, kernel_module, web_module, protocol, port, interface, firewall,
access_control, authentication, sysctl, registry, config, file, directory, environment,
container, virtual_machine, firmware, application_feature, account, certificate, other

EXTRACTION RULES
1. Split genuinely alternative mitigations into separate options. Represent sequential actions
   required by one option as separate ordered operations; never hide a second action as an effect.
2. Each operation needs an explicit action and target plus at least one intended postcondition.
   Exclude temporary navigation or procedure steps that do not establish a mitigation state.
3. Every option, operation, action, target, effect, applicability condition, and side effect must
   quote the shortest sufficient verbatim evidence_span from SOURCE TEXT.
4. Determine host_actuatability with the ordered decision rules above; use UNCLEAR only for genuine
   unresolved control-plane ambiguity.
5. An effect value is a stable post-action state, not an event. For RESTART, use RUNNING rather than
   RESTARTED. Do not emit an already-existing or merely preserved state as an effect.
6. Effects are intended security-relevant postconditions. Side effects are lost or changed user or
   business capabilities.
7. state_variable names a state location/property and value contains its post-action state. Use
   lower_snake_case and an explicit argument where known.
8. Applicability conditions are extracted only when explicit.
9. Exclude generic vendor pointers, compliance boilerplate, patch-only statements with no concrete
   artifact/version, product headings, and statements that no mitigation exists.
10. Never invent promised rules, commands, parameters, targets, or effects missing from the source.
11. If the passage only describes an existing state and recommends no change, return empty options.
12. Do not assign A-E concepts or any other closed semantic category.

OUTPUT JSON SCHEMA
{
  "cve_id": "CVE-...",
  "source_id": "...",
  "options": [{
    "mitigation_id": "M1",
    "summary": "short factual summary",
    "option_relation": "standalone|alternative|conjunctive",
    "evidence_span": "verbatim source span",
    "applicability": [{"condition": "condition", "evidence_span": "verbatim span"}],
    "operations": [{
      "operation_id": "O1",
      "order": 1,
      "evidence_span": "verbatim operation span",
      "host_actuatability": "HOST|NON_HOST|UNCLEAR",
      "action": {"operator": "CONCRETE_OPERATOR", "phrase": "surface phrase", "evidence_span": "verbatim span"},
      "target": {"namespace": "namespace", "type": "open_lower_snake_case", "name": "target", "evidence_span": "verbatim span"},
      "effects": [{"state_variable": "state(argument)", "operator": "SET|ADD|REMOVE|INCREASE|DECREASE", "value": "post-state", "evidence_span": "verbatim span"}],
      "side_effects": [{"state_variable": "capability_state(name)", "operator": "SET|ADD|REMOVE|INCREASE|DECREASE", "value": "post-state", "evidence_span": "verbatim span"}]
    }]
  }]
}

Return exactly one JSON object, with no Markdown or commentary."""

USER_PROMPT_TEMPLATE = """EXAMPLE SOURCE TEXT:
{example_source}

EXAMPLE OUTPUT:
{example_output_json}

NOW EXTRACT THIS RECORD. Only SOURCE TEXT may supply evidence; description_context is context and must not be quoted as mitigation evidence.
{record_json}"""

INPUT_RECORD_TEMPLATE = """{
  "cve_id": "<CVE identifier>",
  "source_id": "<source passage identifier>",
  "product": null,
  "description_context": null,
  "source_text": "<advisory mitigation passage>"
}"""

FEW_SHOT_SOURCE = (
    "Option 1: Disable the Print Spooler service and restart the host. This disables remote "
    "printing. Option 2: Disable inbound remote printing via Group Policy; this preserves "
    "local printing."
)

FEW_SHOT_OUTPUT = {
    "cve_id": "CVE-EXAMPLE-001",
    "source_id": "CVE-EXAMPLE-001",
    "options": [
        {
            "mitigation_id": "M1",
            "summary": "Disable Print Spooler and restart the host.",
            "option_relation": "alternative",
            "evidence_span": "Disable the Print Spooler service and restart the host. This disables remote printing.",
            "applicability": [],
            "operations": [
                {
                    "operation_id": "O1",
                    "order": 1,
                    "evidence_span": "Disable the Print Spooler service",
                    "host_actuatability": "HOST",
                    "action": {"operator": "DISABLE", "phrase": "Disable", "evidence_span": "Disable"},
                    "target": {
                        "namespace": "service",
                        "type": "system_service",
                        "name": "Print Spooler",
                        "evidence_span": "Print Spooler service",
                    },
                    "effects": [
                        {
                            "state_variable": "service_state(print_spooler)",
                            "operator": "SET",
                            "value": "DISABLED",
                            "evidence_span": "Disable the Print Spooler service",
                        }
                    ],
                    "side_effects": [
                        {
                            "state_variable": "capability_state(remote_printing)",
                            "operator": "SET",
                            "value": "UNAVAILABLE",
                            "evidence_span": "disables remote printing",
                        }
                    ],
                },
                {
                    "operation_id": "O2",
                    "order": 2,
                    "evidence_span": "restart the host",
                    "host_actuatability": "HOST",
                    "action": {"operator": "RESTART", "phrase": "restart", "evidence_span": "restart"},
                    "target": {
                        "namespace": "process",
                        "type": "host_system",
                        "name": "host",
                        "evidence_span": "host",
                    },
                    "effects": [
                        {
                            "state_variable": "runtime_state(host)",
                            "operator": "SET",
                            "value": "RUNNING",
                            "evidence_span": "restart the host",
                        }
                    ],
                    "side_effects": [],
                },
            ],
        },
        {
            "mitigation_id": "M2",
            "summary": "Disable inbound remote printing via Group Policy.",
            "option_relation": "alternative",
            "evidence_span": "Disable inbound remote printing via Group Policy; this preserves local printing.",
            "applicability": [],
            "operations": [
                {
                    "operation_id": "O1",
                    "order": 1,
                    "evidence_span": "Disable inbound remote printing via Group Policy",
                    "host_actuatability": "HOST",
                    "action": {"operator": "DISABLE", "phrase": "Disable", "evidence_span": "Disable"},
                    "target": {
                        "namespace": "access_control",
                        "type": "group_policy",
                        "name": "inbound remote printing",
                        "evidence_span": "inbound remote printing via Group Policy",
                    },
                    "effects": [
                        {
                            "state_variable": "remote_printing_access(inbound)",
                            "operator": "SET",
                            "value": "DENIED",
                            "evidence_span": "Disable inbound remote printing via Group Policy",
                        }
                    ],
                    "side_effects": [],
                }
            ],
        },
    ],
}

REPAIR_PROMPT_TEMPLATE = """Repair every validation issue and return the full corrected JSON object. Do not add unsupported facts. Remove ungrounded options. Never use OTHER, UNKNOWN, or UNSPECIFIED as an action operator; use a concrete grounded operator or omit the operation. This input comes from a curated mitigation-action corpus, so do not return an empty options array when the source contains an explicit recommended action.

VALIDATION ISSUES:
{issues_json}

SOURCE TEXT:
{source_text}

CANDIDATE JSON:
{candidate_json}"""
