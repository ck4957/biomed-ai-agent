"""Curated, verifiable neuroscience & oncology reference corpus for the local Hybrid Vector DB.

Each document carries authentic domain metadata and verifiable primary identifiers (NCT, PMID,
CHEMBL, or FDA-LABEL references) covering clinical pharmacology, resistance mechanisms, boxed
warning monitoring protocols, and target biology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BiomedDocument:
    doc_id: str
    title: str
    domain: str  # 'neuroscience' | 'oncology'
    source_type: str  # 'fda_protocol' | 'clinical_review' | 'target_biology' | 'trial_summary'
    citation_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


DEFAULT_BIOMED_DOCUMENTS: list[BiomedDocument] = [
    BiomedDocument(
        doc_id="kb_neuro_cenobamate_moa",
        title="Cenobamate Dual Mechanism of Action & Persistent Sodium Current Inhibition",
        domain="neuroscience",
        source_type="target_biology",
        citation_id="PMID:31732450",
        text=(
            "Cenobamate (Xcopri, YKP3089) is an FDA-approved antiseizure medication for partial-onset "
            "(focal) seizures in adults with a distinct dual mechanism of action. First, cenobamate "
            "preferentially inhibits persistent voltage-gated sodium currents (INaP) and enhances the "
            "inactivated state of voltage-gated sodium channels, reducing repetitive neuronal firing "
            "without broadly blocking transient sodium currents. Second, cenobamate acts as a positive "
            "allosteric modulator of GABAA ion channels at a non-benzodiazepine binding site, enhancing "
            "tonic and phasic inhibitory neurotransmission. In pivotal randomized Phase 2/3 trials "
            "(NCT01866111 and NCT01397968; Krauss et al., Lancet Neurology, PMID:31732450), adjunctive "
            "cenobamate achieved unprecedented seizure-freedom rates up to 21% at the 400 mg/day dose "
            "in patients with drug-resistant focal epilepsy."
        ),
        metadata={"drug": "cenobamate", "target": "SCN1A / Nav / GABAA", "indication": "focal epilepsy"},
    ),
    BiomedDocument(
        doc_id="kb_neuro_cenobamate_titration_dress",
        title="Cenobamate (Xcopri) Mandatory Slow Titration & DRESS Risk Mitigation",
        domain="neuroscience",
        source_type="fda_protocol",
        citation_id="NCT02535091",
        text=(
            "Early clinical development of cenobamate observed three cases of Drug Reaction with "
            "Eosinophilia and Systemic Symptoms (DRESS), including one fatality, when rapid weekly "
            "dose escalation was used. In the large open-label Phase 3 safety study NCT02535091 "
            "(n=1,339 patients), implementing a strict slow titration schedule—starting at 12.5 mg "
            "once daily for 2 weeks, increasing to 25 mg, 50 mg, 100 mg, 150 mg, and 200 mg every "
            "2 weeks—eliminated DRESS events (0 cases reported). The FDA label for Xcopri also highlights "
            "QT interval shortening (contraindicated in familial short QT syndrome), neurological adverse "
            "reactions (somnolence, dizziness, fatigue, diplopia), and clinically relevant CYP2C19 "
            "inhibition and CYP3A4/2B6 induction requiring dose adjustment of clobazam, phenytoin, and "
            "phenobarbital."
        ),
        metadata={"drug": "cenobamate", "safety_topic": "DRESS / QT shortening / CYP interactions"},
    ),
    BiomedDocument(
        doc_id="kb_neuro_scn1a_nav11_dravet",
        title="SCN1A (Nav1.1) Haploinsufficiency, Inhibitory Interneurons & Antisense Therapies",
        domain="neuroscience",
        source_type="target_biology",
        citation_id="CHEMBL1845",
        text=(
            "Human SCN1A (ChEMBL target CHEMBL1845) encodes the alpha-1 subunit of the voltage-gated "
            "sodium channel Nav1.1, which is predominantly expressed in parvalbumin-positive GABAergic "
            "inhibitory interneurons of the cortex and hippocampus. Loss-of-function mutations in SCN1A "
            "cause haploinsufficiency and Dravet syndrome, a severe developmental and epileptic "
            "encephalopathy. Because traditional sodium channel blockers (such as carbamazepine, "
            "phenytoin, and lamotrigine) further suppress Nav1.1 activity on inhibitory interneurons, "
            "they are generally contraindicated in Dravet syndrome and can exacerbate seizures. "
            "Disease-modifying strategies therefore focus on selective Nav1.1 activators or Targeted "
            "Augmentation of Nuclear Gene Output (TANGO) antisense oligonucleotides such as "
            "zorevunersen (STK-001) to upregulate productive SCN1A mRNA and restore Nav1.1 protein."
        ),
        metadata={"target": "SCN1A / Nav1.1", "chembl_id": "CHEMBL1845", "disease": "Dravet syndrome"},
    ),
    BiomedDocument(
        doc_id="kb_neuro_lecanemab_aria",
        title="Lecanemab (Leqembi) Amyloid Protofibril Mechanism & ARIA-E / ARIA-H Boxed Warning",
        domain="neuroscience",
        source_type="fda_protocol",
        citation_id="NCT03887455",
        text=(
            "Lecanemab (Leqembi) is a humanized IgG1 monoclonal antibody that selectively binds "
            "soluble aggregated amyloid-beta protofibrils, reducing brain amyloid plaque burden in "
            "early Alzheimer's disease. In the pivotal Phase 3 Clarity AD trial (NCT03887455, "
            "n=1,795), lecanemab slowed clinical decline on CDR-SB by 27% at 18 months compared with "
            "placebo. The FDA label carries a Boxed Warning for Amyloid-Related Imaging Abnormalities "
            "(ARIA), presenting as ARIA with edema (ARIA-E) or ARIA with hemosiderin deposition "
            "(ARIA-H, microhemorrhages and superficial siderosis). ApoE e4 homozygotes carry a "
            "substantially higher incidence of symptomatic and serious ARIA compared with heterozygotes "
            "and noncarriers; ApoE e4 genotyping prior to initiation and scheduled brain MRI monitoring "
            "before the 5th, 7th, and 14th infusions are mandatory safety protocols."
        ),
        metadata={"drug": "lecanemab", "target": "Amyloid-beta protofibrils", "safety_topic": "ARIA-E / ARIA-H"},
    ),
    BiomedDocument(
        doc_id="kb_neuro_lrrk2_parkinsons",
        title="LRRK2 Kinase Inhibition, Rab10 Phosphorylation & Lysosomal Biology in Parkinson's",
        domain="neuroscience",
        source_type="target_biology",
        citation_id="CHEMBL1075104",
        text=(
            "Leucine-rich repeat kinase 2 (LRRK2; ChEMBL target CHEMBL1075104) is one of the most "
            "common genetic drivers of familial and sporadic Parkinson's disease, with the pathogenic "
            "G2019S mutation hyperactivating LRRK2 kinase activity. Hyperactive LRRK2 phosphorylates "
            "downstream Rab GTPases (notably Rab10 at Thr73), impairing endolysosomal trafficking and "
            "autophagy. Brain-penetrant small-molecule LRRK2 kinase inhibitors such as BIIB122 (DNL151) "
            "are being evaluated in Phase 2b clinical trials (e.g., LUMA, NCT05348785) using peripheral "
            "pS935-LRRK2 and pT73-Rab10 target engagement biomarkers while monitoring reversible "
            "type II pneumocyte vacuolation observed in preclinical lung safety studies."
        ),
        metadata={"target": "LRRK2", "chembl_id": "CHEMBL1075104", "disease": "Parkinson's disease"},
    ),
    BiomedDocument(
        doc_id="kb_onco_kras_g12c_sotorasib",
        title="KRAS G12C Covalent Inhibition (Sotorasib) & Acquired Resistance Biology in NSCLC",
        domain="oncology",
        source_type="clinical_review",
        citation_id="NCT03600883",
        text=(
            "Sotorasib (Lumakras, AMG 510) is a first-in-class irreversible covalent inhibitor of "
            "KRAS G12C that locks the mutant GTPase in its inactive GDP-bound state by binding the "
            "switch-II pocket (ChEMBL target CHEMBL2189121). In the CodeBreaK 100 study (NCT03600883) "
            "and CodeBreaK 200 Phase 3 trial (NCT04303780), sotorasib demonstrated durable objective "
            "responses and improved progression-free survival over docetaxel in previously treated "
            "KRAS G12C-mutated locally advanced or metastatic NSCLC. Key FDA label warnings include "
            "hepatotoxicity (ALT/AST elevations requiring liver function monitoring every 3 weeks "
            "initially, especially after prior anti-PD-1/PD-L1 checkpoint therapy) and interstitial "
            "lung disease (ILD)/pneumonitis. Acquired resistance frequently arises via secondary KRAS "
            "mutations (Y96D, R68S), RTK-SHP2-SOS1 reactivation, or MET amplification."
        ),
        metadata={"drug": "sotorasib", "target": "KRAS G12C", "indication": "NSCLC"},
    ),
    BiomedDocument(
        doc_id="kb_onco_tdxd_ild_protocol",
        title="Trastuzumab Deruxtecan (Enhertu) ADC Payload Biology & ILD Management Protocol",
        domain="oncology",
        source_type="fda_protocol",
        citation_id="NCT03529110",
        text=(
            "Fam-trastuzumab deruxtecan-nxki (T-DXd, Enhertu) is a HER2-directed antibody-drug "
            "conjugate (ADC) linking a humanized anti-HER2 IgG1 antibody via a tumor-selective "
            "cleavable tetrapeptide linker to a potent topoisomerase I inhibitor payload (DXd) at a "
            "high drug-to-antibody ratio (~8). The membrane-permeable DXd payload produces a strong "
            "bystander antitumor effect across HER2-positive and HER2-low breast cancer (DESTINY-Breast03, "
            "NCT03529110) and HER2-mutant NSCLC. Its FDA Boxed Warning highlights potentially fatal "
            "Interstitial Lung Disease (ILD) and pneumonitis as well as embryo-fetal toxicity. Proactive "
            "clinical guidelines mandate immediate treatment interruption and systemic corticosteroids "
            "(>=0.5 mg/kg/day prednisolone equivalent) even for asymptomatic Grade 1 ILD, and permanent "
            "discontinuation for any Grade 2 or higher ILD/pneumonitis."
        ),
        metadata={"drug": "fam-trastuzumab deruxtecan-nxki", "target": "HER2 / ERBB2", "safety_topic": "ILD / pneumonitis"},
    ),
    BiomedDocument(
        doc_id="kb_onco_osimertinib_egfr",
        title="Osimertinib (Tagrisso) Third-Generation EGFR TKI & C797S Resistance Pathways",
        domain="oncology",
        source_type="clinical_review",
        citation_id="CHEMBL203",
        text=(
            "Osimertinib (Tagrisso) is an irreversible, CNS-penetrant third-generation EGFR tyrosine "
            "kinase inhibitor (ChEMBL target CHEMBL203) selective for both EGFR sensitizing mutations "
            "(exon 19 deletions, L858R) and the T790M gatekeeper resistance mutation while sparing "
            "wild-type EGFR. In the FLAURA Phase 3 trial (NCT02296125), first-line osimertinib "
            "significantly improved median overall survival and CNS progression-free survival in "
            "EGFR-mutant metastatic NSCLC. Key FDA label warnings include ILD/pneumonitis, QTc interval "
            "prolongation, cardiomyopathy (left ventricular ejection fraction decline), and keratitis. "
            "Dominant acquired resistance mechanisms include on-target EGFR C797S mutation disrupting "
            "covalent cysteine binding and MET gene amplification."
        ),
        metadata={"drug": "osimertinib", "target": "EGFR", "chembl_id": "CHEMBL203", "indication": "NSCLC"},
    ),
    BiomedDocument(
        doc_id="kb_onco_venetoclax_tls",
        title="Venetoclax BCL-2 Inhibition & Tumor Lysis Syndrome (TLS) Ramp-Up Protocol",
        domain="oncology",
        source_type="fda_protocol",
        citation_id="CHEMBL4860",
        text=(
            "Venetoclax (Venclexta) is a selective oral small-molecule inhibitor of the anti-apoptotic "
            "protein BCL-2 (ChEMBL target CHEMBL4860) approved for chronic lymphocytic leukemia (CLL), "
            "small lymphocytic lymphoma (SLL), and acute myeloid leukemia (AML) in combination regimens. "
            "Because rapid BCL-2 inhibition triggers massive apoptosis of malignant lymphocytes, "
            "venetoclax carries a critical FDA warning for Tumor Lysis Syndrome (TLS), including fatal "
            "hyperkalemia, hyperphosphatemia, hypocalcemia, and acute renal failure. Mitigation requires "
            "tumor-burden risk stratification, aggressive hydration, anti-hyperuricemics (allopurinol or "
            "rasburicase), blood chemistry monitoring, and a mandatory 5-week weekly ramp-up schedule "
            "(20 mg -> 50 mg -> 100 mg -> 200 mg -> 400 mg daily) in CLL/SLL."
        ),
        metadata={"drug": "venetoclax", "target": "BCL-2", "chembl_id": "CHEMBL4860", "safety_topic": "Tumor Lysis Syndrome"},
    ),
]
