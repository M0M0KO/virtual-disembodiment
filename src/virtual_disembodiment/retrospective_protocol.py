"""Source-grounded intake, participant grouping, and timestamped run freezes."""
from __future__ import annotations

from collections import Counter
import csv
import io
from pathlib import Path
import re
import zipfile

from .run_io import atomic_json, file_hash, object_hash, read_json, require_same_or_new, utcnow
from .splits import grouped_participant_split


DOSE_SOURCE = 'https://arxiv.org/html/2607.02570v1'
DOSE_EEG = ('Intellivue/EEG_1', 'Intellivue/EEG_2')
DOSE_ECG = 'Intellivue/ECG_II'
LABEL_COLUMNS = frozenset(('SOC', 'MOAAS', 'EVENT', 'Misc', 'Endoscopy'))


def metadata_ids(archive):
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith('DOSE-I_metadata.csv')]
        if len(names) != 1:
            raise ValueError('Expected one authoritative metadata CSV')
        reader = csv.DictReader(io.StringIO(z.read(names[0]).decode('utf-8-sig')))
        ids = [str(int(row['ID'])) for row in reader]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate study IDs; participant grouping requires reconciliation')
    return ids


def dose_records(archive, ids):
    records = []
    with zipfile.ZipFile(archive) as z:
        for member in sorted(z.infolist(), key=lambda x: x.filename):
            if member.is_dir():
                continue
            match = re.fullmatch(r'data/10-(\d+)\.csv', member.filename)
            if not match:
                raise ValueError('Unexpected DOSE-I raw archive member: '+member.filename)
            subject_id = str(int(match.group(1)))
            if subject_id not in ids:
                raise ValueError('CSV has no matching source study ID: '+member.filename)
            with z.open(member) as stream:
                columns = stream.readline().decode('utf-8-sig').strip().split(',')
            if not {'Time', *DOSE_EEG, DOSE_ECG}.issubset(columns):
                raise ValueError('Required timestamp/EEG/ECG columns absent: '+member.filename)
            records.append({'recording_id': Path(member.filename).stem,
                            'participant_id': 'DOSE-I-'+subject_id,
                            'study_id': subject_id, 'archive_member': member.filename,
                            'uncompressed_bytes': member.file_size, 'zip_crc32': member.CRC,
                            'columns': columns})
    if {r['study_id'] for r in records} != set(ids):
        raise ValueError('Metadata-to-raw membership differs')
    return records


def create_intake(project, config, output):
    """Freeze grouping using IDs only; never read outcome columns for splitting."""
    project, output = Path(project), Path(output)
    raw = project/'data/raw/dose_i/18483292'
    source_jobs = read_json(project/'data/manifests/sources.json')['jobs']
    dose_jobs = [j for j in source_jobs if j['dataset']=='dose_i']
    expected = {'dose_i/18483292/' + n + '.zip' for n in ('metadata','data','static')}
    if len(dose_jobs) != 3 or {j['relative_path'] for j in dose_jobs} != expected:
        raise ValueError('Expected exactly the three DOSE-I v1 archives')
    source_checks = []
    for job in dose_jobs:
        p = project/'data/raw'/job['relative_path']
        if not p.is_file() or p.stat().st_size != job['bytes']:
            raise ValueError('Source size conflict: '+str(p))
        algorithm = job.get('checksum_algorithm')
        if not algorithm or not job.get('checksum'):
            raise ValueError('Missing publisher checksum')
        actual = file_hash(p, algorithm)
        if algorithm and actual != job['checksum']:
            raise ValueError('Publisher checksum conflict: '+str(p))
        source_checks.append({'relative_path':job['relative_path'], 'bytes':p.stat().st_size,
                              'publisher_checksum_algorithm':algorithm,
                              'publisher_checksum':actual, 'sha256':file_hash(p)})
    ids = metadata_ids(raw/'metadata.zip')
    records = dose_records(raw/'data.zip', ids)
    with zipfile.ZipFile(raw/'static.zip') as z:
        name=next(n for n in z.namelist() if n.endswith('DOSE-I_static_data.csv'))
        reader=csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig')))
        handedness={str(int(row['ID'])):row['handedness'].strip().lower() for row in reader}
    split = grouped_participant_split([r['participant_id'] for r in records],
                                     seed=config['split']['seed'],
                                     ratios=tuple(config['split']['ratios']))
    for record in records:
        record.update(split=split.assignments[record['participant_id']],
                      dataset='DOSE-I', accession='18483292', version='v1',
                      eeg_sample_rate_hz=125.0, ecg_sample_rate_hz=250.0,
                      eeg_unit='uV', ecg_unit='mV',
                      id_mapping_source=DOSE_SOURCE+'#S6',
                      units_and_sampling_source=DOSE_SOURCE+'#S5.T1',
                      participant_linkage_basis='publisher study/subject ID, not a name or personal identifier',
                      clock_basis='shared source Time column; verify monotonic 4-ms grid in preprocessing',
                      eeg_montage=(['Fp1-Fp2','Fz-F8'] if handedness.get(record['study_id'])=='left'
                                   else ['Fp2-Fp1','Fz-F7'] if handedness.get(record['study_id'])=='right' else None),
                      source_handedness=handedness.get(record['study_id']),
                      montage_note='Publisher reports mirrored placement in left-handed subjects',
                      respiration_measured_independently=False)
    manifest = {'schema':1, 'dataset':'DOSE-I', 'source':DOSE_SOURCE,
                'source_checks':source_checks, 'records':records,
                'split_seed':config['split']['seed'], 'split_ratios':config['split']['ratios'],
                'split_counts':dict(Counter(r['split'] for r in records)),
                'labels_used_for_split':False,
                'provenance':{'mapping':'Table 6.1 and section 5.1, publisher technical report v1',
                              'physical_units':'Table 5.1',
                              'license':'Zenodo CC-BY-4.0 plus archived Data_Use_Agreement.txt'},
                'configuration_sha256':object_hash(config)}
    require_same_or_new(output/'dose_manifest.json', manifest)
    # Date is a separate event record so resuming cannot silently alter a freeze.
    if not (output/'freeze_event.json').exists():
        atomic_json(output/'freeze_event.json', {'created_utc':utcnow(),
                    'manifest_sha256':object_hash(manifest), 'configuration_sha256':object_hash(config),
                    'scope':'open-data retrospective development; protected outcomes unopened',
                    'choice_status':'dated engineering starting values, not a retrospective preregistration',
                    'protected_test_authorized_by_validation_gate_only':True})
    return manifest
