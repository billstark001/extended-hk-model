"""Output locations owned by paper studies; raw/statistics inputs live in ehk.analysis.locations."""

from common.settings import register_path

MAIN_SCAN_OUTPUT = register_path("EHK_MAIN_SCAN_OUTPUT_DIR", "outputs/experiments/paper/main_scan")
CONFIDENCE_BOUNDARY_OUTPUT = register_path("EHK_CONFIDENCE_BOUNDARY_OUTPUT_DIR", "outputs/experiments/paper/sensitivity/confidence_boundary")
NETWORK_STRUCTURE_OUTPUT = register_path("EHK_NETWORK_STRUCTURE_OUTPUT_DIR", "outputs/experiments/paper/mechanisms/network_structure")
PATHWAY_FORMATION_OUTPUT = register_path("EHK_PATHWAY_FORMATION_OUTPUT_DIR", "outputs/experiments/paper/mechanisms/pathway_formation")
REPOSTING_OUTPUT = register_path("EHK_REPOSTING_OUTPUT_DIR", "outputs/experiments/paper/reposting/natural_evolution")
FORCE_LANDSCAPE_OUTPUT = register_path("EHK_FORCE_LANDSCAPE_OUTPUT_DIR", "outputs/experiments/paper/mechanisms/force_landscape")
ILLUSTRATION_OUTPUT = register_path("EHK_ILLUSTRATION_OUTPUT_DIR", "outputs/experiments/paper/mechanisms/pathway_formation/illustrations")
