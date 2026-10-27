import subprocess

from django.core.management.base import BaseCommand

from openuav_manager.deepgis_pose import CONTAINER_PREFIX, enroll, protected_containers, vehicle_id


class Command(BaseCommand):
    help = ("Start the DeepGIS pose agent in running OpenUAV sim containers "
            "(all of them, or the names given), so they appear on the DeepGIS globe.")

    def add_arguments(self, parser):
        parser.add_argument("containers", nargs="*")

    def handle(self, *args, **options):
        names = options["containers"]
        if not names:
            out = subprocess.run(["docker", "ps", "--filter", f"name=^{CONTAINER_PREFIX}",
                                  "--format", "{{.Names}}"], capture_output=True, text=True, check=True)
            names = out.stdout.split()
        skip = protected_containers()
        for name in names:
            if name in skip:
                self.stdout.write(f"{name}: protected, skipped")
            else:
                self.stdout.write(f"{name}: {'started as ' + vehicle_id(name) if enroll(name) else 'not started'}")
