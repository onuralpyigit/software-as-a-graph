# Background and Related Work

## Digital twins: maturity and model-driven engineering

define the digital twin as a virtual representation of a physical asset throughout its life cycle and distinguish the digital twin *prototype* (DTP), which precedes any physical instance, from the digital twin *instance* (DTI) of a deployed asset and the *aggregate* (DTA) of many instances. identify fidelity as a central open issue. grade the data flow between model and object: *digital models* (manual both ways), *digital shadows* (automatic object-to-model) and *digital twins* (automatic both ways). argue that a twin needs a physical counterpart. ISO 23247-1 states equivalent requirements for manufacturing twins . We use Grieves’s vocabulary to place our work: before deployment we build a DTP whose physical role is played by a generated emulation, and we use Kritzinger’s ladder only to grade the data flow between the model and that emulation (§<a href="#sec:maturity" data-reference-type="ref" data-reference="sec:maturity">[sec:maturity]</a>).

Model-driven engineering (MDE) treats models as primary artefacts linked by automated transformations . and note the difficulty of managing heterogeneous models and of synchronising data and models, and report verification gaps in industrial twin platforms. (356 studies) found few systematic methods and evaluations; identified the quantification of fidelity and round-trip synchronisation as open issues for MDE of digital twins; and list traceability, uncertainty and consistency as grand challenges. introduce digital-twin engineering through an incubator case study. synthesise a twin’s information system from MontiArc and UML/P models, and TwinOps  combines AADL/Modelica with DevOps for an existing physical asset. We instead generate the twin’s physical stand-in from the architecture model.

Round-tripping between models is the subject of bidirectional transformation (BX) theory, which defines a consistency relation between two models and requires synchronisers to be well behaved . Our two directions are not a BX in that sense: M2S is a one-way generator and S2M is a statistical estimator. We therefore state a correctness property for M2S and a tolerance-based consistency relation for S2M (§<a href="#sec:transformations" data-reference-type="ref" data-reference="sec:transformations">[sec:transformations]</a>) rather than claiming BX laws.

## Runtime models, architectural analysis and emulation

*Models@run.time* keeps a causally connected self-representation for online adaptation ; our twin is used for offline pre-deployment verification and batch calibration. Architecture-level dependability and performance models include reliability modelling , the AADL Error-Model Annex , MARTE  and Palladio . Closest in scope, extend Palladio with a metamodel for event-based communication and a platform-aware model-to-model transformation for performance prediction of publish–subscribe architectures; they predict performance analytically and do not generate an executable counterpart. In robotics, ROSDiscover  and HAROS  recover ROS architecture models statically for checking. For calibration, extract performance models from logs and CIPM  continuously calibrates Palladio models from monitoring. Because our counterpart is generated from the model, our S2M path must also establish which parameters are identifiable (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>) and which agreement is independent (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">[sec:independence]</a>).

On the execution side, Mininet  and Containernet  emulate distributed topologies on one machine, and chaos engineering  and Filibuster  inject faults into running services. We draw on simulation validation  for non-circular validation; unlike computer-model calibration in the sense of , we do not fit an explicit discrepancy model, but report residual divergence descriptively.

## Positioning against related work

Table <a href="#tab:related_work" data-reference-type="ref" data-reference="tab:related_work">[tab:related_work]</a> compares representative approaches on five capabilities. The columns were chosen by us to reflect this paper’s contributions, so the comparison shows where the approaches differ in scope rather than ranking them; for this work, partial marks record limits discussed in §<a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">[sec:threats]</a>.

<div class="tabularx">

@&gt;p0.27 Y c c c c c@ Approach & Primary focus & Views & M2S & Faults & S2M+Id & Fidelity  
& MontiArc + UML/P DT information-system synthesis & ∘ & – & – & – & –  
TwinOps  & AADL/Modelica + DevOps for CPS twins & ∘ & – & – & – & –  
& Conceptual MDE + data life-cycle framework & ∘ & – & – & ∘ & –  
& DT platform requirements & MDE mapping study & ∘ & – & – & ∘ & ∘  
Palladio events  & Performance models of event-based architectures & ∘ & – & – & – & –  
Palladio + CIPM  & Continuous calibration of architectural performance models & ∘ & – & – & ∘<sup>*a*</sup> & –  
AADL EMV2  & Architecture-level fault & error modelling & ∘ & – & ∘ & – & –  
ROSDiscover / HAROS  & Static recovery and checking of ROS architectures & ∘ & – & – & – & –  
Containernet  & Container-based network emulation testbed & – & • & – & – & –  
Filibuster  & Service-level fault injection in microservices & – & – & ∘ & – & –  
**This work (SaG)** & **Pre-deployment architectural DTP for pub–sub middleware** & • & • & ∘<sup>*b*</sup> & • & ∘<sup>*c*</sup>  
  

</div>

---

← [sec1_introduction](sec1_introduction.md) | [Index](../draft.md) | [sec3_architecture](sec3_architecture.md) →
