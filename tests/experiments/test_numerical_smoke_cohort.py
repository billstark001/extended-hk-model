"""Cohort identities remain qualified by profile when task names collide."""
import pandas as pd

from ehk.domain import rows_frame
from tests.experiments.numerical_fixtures import path
from experiments.paper.validation.numerical_measurement.collector import select_tasks


def test_three_profile_cohort_keeps_every_paired_arm_with_same_task_name(tmp_path):
    profiles=('staged','staged_timing','recommender_variants')
    paths=rows_frame([path(tmp_path/profile/arm,profile=profile,task_id='same-name',arm=arm)
                     for profile in profiles for arm in ('hold','switch')])
    points=pd.DataFrame([dict(profile=row.profile,task_id=row.task_id,stage=row.stage,arm=row.arm,
        step=step,I_p=.2,I_s=.8,I_h=.3) for row in paths.itertuples() for step in (0,8)])
    chosen,selection=select_tasks(paths,points,max_tasks=3)
    assert selection.selected_tasks==3
    assert set(zip(chosen.profile,chosen.task_id))=={(profile,'same-name') for profile in profiles}
    assert all(set(group.arm)=={'hold','switch'} for _,group in chosen.groupby(['profile','task_id']))
