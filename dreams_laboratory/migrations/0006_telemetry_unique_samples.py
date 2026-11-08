from django.db import migrations, models
from django.db.models import Min


def drop_duplicates(apps, schema_editor):
    """Keep the first row of each (session, timestamp_usec) so the unique constraint can be added."""
    for name in ('LocalPositionOdom', 'GPSFixRaw', 'GPSFixEstimated'):
        model = apps.get_model('dreams_laboratory', name)
        keep = (model.objects.order_by().values('session', 'timestamp_usec')
                .annotate(first=Min('id')).values_list('first', flat=True))
        model.objects.exclude(id__in=list(keep)).delete()


class Migration(migrations.Migration):

    dependencies = [
        ('dreams_laboratory', '0005_people_status_and_history'),
    ]

    operations = [
        migrations.RunPython(drop_duplicates, migrations.RunPython.noop),
        migrations.AddConstraint(
            model_name='localpositionodom',
            constraint=models.UniqueConstraint(fields=('session', 'timestamp_usec'), name='uniq_odom_session_usec'),
        ),
        migrations.AddConstraint(
            model_name='gpsfixraw',
            constraint=models.UniqueConstraint(fields=('session', 'timestamp_usec'), name='uniq_gpsraw_session_usec'),
        ),
        migrations.AddConstraint(
            model_name='gpsfixestimated',
            constraint=models.UniqueConstraint(fields=('session', 'timestamp_usec'), name='uniq_gpsest_session_usec'),
        ),
    ]
