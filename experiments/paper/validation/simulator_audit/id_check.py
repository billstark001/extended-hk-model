"""Independent exact-tie diagnostic for the two modern runtime sources."""
import json
import subprocess
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import canonical, fingerprint, read_json, sha
from common.io.references import portable_path
from common.runtime.environment import runtime_environment
from common.runtime.go import source_manifest


def permutation_audit(source, output, *, corrected):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).parent / 'native'
    inputs = dict(source=portable_path(source, base=output), source_sha256=fingerprint(source_manifest(source)),
                  test_sha256=sha(native / 'permutation_test.go'), corrected=corrected)
    manifest = output / 'inputs.json'
    if manifest.exists():
        saved = read_json(manifest)
        if canonical({k:v for k,v in saved.items() if k != 'source'}) != canonical({k:v for k,v in inputs.items() if k != 'source'}):
            raise ValueError('ID permutation audit inputs changed; use a new output')
    else:
        freeze_manifest(manifest, inputs)
    modfile = output / 'go.mod'
    modfile.write_text((native / 'go.mod').read_text() + '\nreplace smp => ' + json.dumps(str(source)) + '\n')
    env = runtime_environment()
    env['EHK_RANKED_AUDIT_OUTPUT'] = str(output)
    subprocess.run(['go', 'mod', 'tidy', '-modfile', str(modfile)], cwd=native, env=env, check=True, capture_output=True)
    result = subprocess.run(['go', 'test', '-modfile', str(modfile), '-count=1', '-json', '-run', '^TestIDPermutationUniformity$', '.'],
                            cwd=native, env=env, text=True, capture_output=True)
    (output / 'go-test.jsonl').write_text(result.stdout, encoding='utf-8')
    (output / 'go-test.stderr').write_text(result.stderr, encoding='utf-8')
    if corrected and result.returncode:
        raise RuntimeError('corrected ID-permutation audit failed; inspect ' + str(output))
    evidence = output / 'id-permutation.json'
    if not evidence.is_file() or len(read_json(evidence)) != 9:
        raise RuntimeError('ID-permutation test did not execute all nine configurations')
    if not corrected and (result.returncode == 0 or 'nonuniform tied selection' not in result.stdout):
        raise RuntimeError('old build did not exhibit the prespecified tie-bias diagnostic')
    return dict(state='passed' if corrected else 'expected_old_bias_detected', source=inputs,
                result_sha256=sha(evidence), test_log_sha256=sha(output / 'go-test.jsonl'))



def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pre-fix-source', type=Path, required=True)
    parser.add_argument('--current-source', type=Path, required=True)
    args = parser.parse_args()
    for name, source in [('pre_fix', args.pre_fix_source), ('current', args.current_source)]:
        permutation_audit(source, args.output/name, corrected=name=='current')

if __name__ == '__main__':
    main()
