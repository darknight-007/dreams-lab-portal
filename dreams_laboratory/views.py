import os
import json
import logging
import numpy as np
import io
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d  # Correct import for convolve2d
from django.shortcuts import render, redirect
from matplotlib.backends.backend_svg import FigureCanvasSVG
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import DatabaseError, transaction
from django.utils import timezone
from django.http import FileResponse, HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods, require_POST
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from io import BytesIO
from dreams_laboratory.quiz_views import get_correct_answers  # Import the get_correct_answers function

import subprocess
import os
from .models import People, Research, Publication, Project, Asset, FundingSource, QuizSubmission, QuizProgress
from . import ses598_readiness as readiness
from django.http import JsonResponse
import json
import os
from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import subprocess
import tempfile
from django.http import JsonResponse
from django.shortcuts import render

import numpy as np
from scipy.interpolate import interp1d

from django.conf import settings
from urllib.parse import urljoin

import uuid

from django.shortcuts import render
from django.http import JsonResponse
from .tutorials import TutorialManager

tutorial_manager = TutorialManager()

# Set up logging
logger = logging.getLogger(__name__)

# Remove global docker client initialization

@csrf_exempt
def image_buddy_view(request):
    """Render the Image Buddy interface."""
    return render(request, 'widgets/image_buddy.html')


@csrf_exempt
def apply_filters(request):
    """
    Apply filters and transformations to a synthetic image and return SVG data.
    """
    if request.method == "POST":
        try:
            # Parse the POST data
            data = json.loads(request.body)
            brightness = float(data.get("brightness", 1.0))
            contrast = float(data.get("contrast", 1.0))
            filter_type = data.get("filterType", "none")

            # Generate a synthetic gradient image
            x = np.linspace(0, 1, 256)
            synthetic_image = np.outer(x, x)

            # Apply brightness and contrast adjustments
            transformed_image = synthetic_image * contrast + (brightness - 1)
            transformed_image = np.clip(transformed_image, 0, 1)  # Ensure pixel values are valid

            # Apply filters based on user selection
            if filter_type == "blur":
                transformed_image = gaussian_filter(transformed_image, sigma=3)
            elif filter_type == "sharpen":
                kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                transformed_image = convolve2d(transformed_image, kernel, mode="same", boundary="symm")
            elif filter_type == "edge_detect":
                kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
                transformed_image = convolve2d(transformed_image, kernel, mode="same", boundary="symm")

            # Generate SVG visualization using matplotlib
            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            ax.imshow(transformed_image, cmap="gray", interpolation="nearest")
            ax.axis("off")
            output = io.StringIO()
            FigureCanvasSVG(fig).print_svg(output)

            return JsonResponse({"svg": output.getvalue()})

        except Exception as e:
            logger.error(f"Error in apply_filters: {e}")
            return JsonResponse({"error": f"An error occurred: {e}"}, status=500)

    return JsonResponse({"error": "Invalid request method. Use POST."}, status=405)


@csrf_exempt
def initiate_login_view(request):
    """Render the initiate login template."""
    return render(request, 'initiate_login.html')


@csrf_exempt
def initiate_login(request):
    """Send a Twilio verification code to the phone number."""
    if request.method == "POST":
        data = json.loads(request.body)
        phone_number = data.get("phone_number")

        if not phone_number:
            return JsonResponse({"error": "Phone number is required."}, status=400)

        try:
            # Check if user exists
            user, created = User.objects.get_or_create(
                phone_number=phone_number,
                defaults={"username": phone_number, "is_active": True}
            )

            if created:
                # User was created (new user)
                user.set_unusable_password()  # Ensure password is empty for now
                user.save()

            # Send verification code via Twilio
            status = twilio_client.send_verification(phone_number)

            return JsonResponse({
                "status": "Verification code sent.",
                "new_user": created  # Indicate if a new user was registered
            }, status=200)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "Invalid request method."}, status=400)


@csrf_exempt
def verify_login_view(request):
    """Render the verify login template."""
    return render(request, 'verify_login.html')


@csrf_exempt
def generate_batch_report(request):
    """
    Generate calculations and renders for all models, and return a summary report.
    """
    if request.method == "POST":
        try:
            # Load all models
            models_dir = os.path.join(settings.BASE_DIR, "moon-rocks")
            output_dir = os.path.join(settings.MEDIA_ROOT, "batch_outputs")
            os.makedirs(output_dir, exist_ok=True)

            models = []

            # Collect models
            for root, _, files in os.walk(models_dir):
                for file in files:
                    if file.endswith(".obj"):  # Only include .obj files
                        full_path = os.path.join(root, file)
                        models.append({"name": file, "path": full_path})

            report = []

            # Process each model
            for model in models:
                model_name = model["name"]
                model_path = model["path"]
                output_folder = os.path.join(output_dir, model_name.replace(".obj", ""))

                # Ensure output folder exists
                os.makedirs(output_folder, exist_ok=True)

                # Run Blender script for the current model
                try:
                    subprocess.run([
                        "blender", "--background", "--python", os.path.join(settings.BASE_DIR, "run_blender.py"),
                        "--", "8.44", "19.71", "290", "5.43", "1.25", model_path, output_folder
                    ], check=True)

                    # Correctly generate image URLs using MEDIA_URL
                    rendered_images = {
                        "left_camera": urljoin(settings.MEDIA_URL,
                                               f"batch_outputs/{model_name.replace('.obj', '')}/left_camera.png"),
                        "right_camera": urljoin(settings.MEDIA_URL,
                                                f"batch_outputs/{model_name.replace('.obj', '')}/right_camera.png"),
                        "disparity_map": urljoin(settings.MEDIA_URL,
                                                 f"batch_outputs/{model_name.replace('.obj', '')}/disparity_map.png"),
                        "depth_map": urljoin(settings.MEDIA_URL,
                                             f"batch_outputs/{model_name.replace('.obj', '')}/depth_map.png"),
                    }

                    # Generate summary data
                    summary = {
                        "model": model_name,
                        "images": rendered_images,
                        "status": "success"
                    }
                    report.append(summary)

                except subprocess.CalledProcessError as e:
                    report.append({
                        "model": model_name,
                        "status": "error",
                        "details": str(e)
                    })

            return JsonResponse({"status": "completed", "report": report})

        except Exception as e:
            return JsonResponse({"status": "error", "details": str(e)}, status=500)

    return JsonResponse({"error": "Invalid request method"}, status=400)


@csrf_exempt
def verify_login(request):
    """
    Verify the Twilio code and update the user's details if needed.
    """
    if request.method == "POST":
        data = json.loads(request.body)
        phone_number = data.get("phone_number")
        code = data.get("code")
        first_name = data.get("first_name")
        last_name = data.get("last_name")

        if not phone_number or not code:
            return JsonResponse({"error": "Phone number and verification code are required."}, status=400)

        # Verify the Twilio code
        status = twilio_client.check_verification(phone_number, code)
        if status == "approved":
            try:
                # Fetch the user by phone number
                user = User.objects.get(phone_number=phone_number)

                # Update user's name if provided
                if first_name:
                    user.first_name = first_name
                if last_name:
                    user.last_name = last_name

                # Mark the phone number as verified
                user.is_phone_verified = True
                user.save()

                backend = get_backends()[0]  # Use the first configured backend
                user.backend = f"{backend.__module__}.{backend.__class__.__name__}"

                # Log the user in
                login(request, user)
                return JsonResponse({
                    "status": "Verification successful. User logged in.",
                    "first_name": user.first_name,
                    "last_name": user.last_name,
                }, status=200)
            except User.DoesNotExist:
                return JsonResponse({"error": "User does not exist."}, status=404)
        else:
            return JsonResponse({"error": "Invalid verification code."}, status=400)

    return JsonResponse({"error": "Invalid request method."}, status=400)


@csrf_exempt
def run_blender(request):
    if request.method == "POST":
        # Parse parameters from the frontend

        data = json.loads(request.body)
        selected_model = data.get("selectedModel", "")

        # Construct the full file path for the selected model
        model_path = os.path.join(settings.BASE_DIR, "moon-rocks", selected_model)

        # Validate file existence
        if not os.path.exists(model_path):
            return JsonResponse({"status": "error", "details": f"Model not found: {model_path}"}, status=404)

        # Paths for output
        output_folder = os.path.join(settings.MEDIA_ROOT, "render_outputs")
        os.makedirs(output_folder, exist_ok=True)

        try:
            # Run Blender script with arguments
            blender_script_path = os.path.join(os.getcwd(), "run_blender.py")
            subprocess.run(
                [
                    "blender", "--background", "--python", blender_script_path,
                    "--", str(data["sensorWidth"]), str(data["focalLength"]),
                    str(data["baseline"]), str(data["distance"]), str(data["toeInAngle"]),
                    model_path, output_folder
                ],
                check=True
            )

            return JsonResponse({"status": "success"})
        except subprocess.CalledProcessError as e:
            return JsonResponse({"status": "error", "details": str(e)}, status=500)
    else:
        return JsonResponse({"status": "error", "details": "Invalid request method."}, status=400)


def get_models(request):
    models_dir = os.path.join(settings.BASE_DIR, "moon-rocks")
    models = []

    for root, _, files in os.walk(models_dir):
        for file in files:
            if file.endswith(".obj"):  # Only include .obj files
                rel_path = os.path.relpath(os.path.join(root, file), models_dir)
                models.append({"name": file, "path": rel_path})

    return JsonResponse(models, safe=False)


# Worlds linked from the DeepGIS home page; each opens in the deepgis-xr 3D viewer
SOLAR_SYSTEM = [
    {"title": "Earth and the Moon", "blurb": "Our home planet with live data layers, and the Moon from the Apollo landing sites to the south pole.",
     "bodies": [
         {"name": "Earth", "url": "/label/3d/search/", "hook": "Search, data layers and 3D terrain", "light": "#7cc4ff", "dark": "#1d4e89"},
         {"name": "Moon", "url": "/label/3d/moon/", "hook": "Apollo sites, Tycho, Shackleton and the south pole", "light": "#e6e6e6", "dark": "#6b6b6b"},
     ]},
    {"title": "Inner planets", "blurb": "The rocky worlds closest to the Sun.",
     "bodies": [
         {"name": "Mercury", "url": "/label/3d/planet/mercury/", "hook": "Caloris Planitia", "light": "#c9bcae", "dark": "#5e5348"},
         {"name": "Venus", "url": "/label/3d/planet/venus/", "hook": "Maxwell Montes, Aphrodite Terra", "light": "#f5d58a", "dark": "#a8742a"},
         {"name": "Mars", "url": "/label/3d/planet/mars/", "hook": "Olympus Mons, Valles Marineris, Jezero", "light": "#f08a5d", "dark": "#7a2408"},
     ]},
    {"title": "Moons of Jupiter", "blurb": "The Galilean moons: the most volcanic world in the Solar System and icy shells over hidden oceans.",
     "bodies": [
         {"name": "Io", "url": "/label/3d/planet/io/", "hook": "Loki Patera, Pele", "light": "#fff3a0", "dark": "#b0902a"},
         {"name": "Europa", "url": "/label/3d/planet/europa/", "hook": "Pwyll, Conamara Chaos", "light": "#f3eadb", "dark": "#9c8467"},
         {"name": "Ganymede", "url": "/label/3d/planet/ganymede/", "hook": "Galileo Regio, Osiris", "light": "#c9c2b6", "dark": "#5a544c"},
         {"name": "Callisto", "url": "/label/3d/planet/callisto/", "hook": "Valhalla, Asgard", "light": "#9e9080", "dark": "#3b332b"},
     ]},
    {"title": "Moon of Saturn", "blurb": "Titan, the only moon with a thick atmosphere, and lakes and seas of liquid methane.",
     "bodies": [
         {"name": "Titan", "url": "/label/3d/planet/titan/", "hook": "Kraken Mare, Ligeia Mare", "light": "#f2c46d", "dark": "#8a5a1c"},
     ]},
    {"title": "Pluto system", "blurb": "The dwarf planet and its largest moon, mapped by New Horizons.",
     "bodies": [
         {"name": "Pluto", "url": "/label/3d/planet/pluto/", "hook": "Sputnik Planitia, Tombaugh Regio", "light": "#f1d9b8", "dark": "#8a6440"},
         {"name": "Charon", "url": "/label/3d/planet/charon/", "hook": "Argo Chasma, Kubrick Mons", "light": "#c7c3bf", "dark": "#5a5652"},
     ]},
]


def home_view(request):
    # Fetch model objects from database
    people = People.objects.filter(status=People.CURRENT).select_related('role').order_by(
        'role__display_order', '-graduation_year', 'last_name')
    alumni = People.objects.filter(status=People.ALUMNI).select_related('role').order_by('last_name', 'first_name')
    research_areas = Research.objects.all().order_by('-effort')
    publications = Publication.objects.exclude(title__iexact='Generic')
    projects = Project.objects.all()
    assets = Asset.objects.all()
    funding_source = FundingSource.objects.all()
    
    # Pass data to the template
    context = {
        'people': people,
        'alumni': alumni,
        'research_areas': research_areas,
        'publications': publications,
        'projects': projects,
        'assets': assets,
        'funding_source': funding_source,
        'solar_system': SOLAR_SYSTEM,
    }
    return render(request, 'deepgis_home.html', context)


def stereo_buddy_view(request):
    return render(request, 'widgets/stereo_buddy.html')


def gaussian_processes_buddy_view(request):
    return render(request, 'widgets/gaussian_processes_buddy.html')


def param_estimation_buddy_view(request):
    return render(request, 'widgets/param_estimation_buddy.html')


def slam_buddy_view(request):
    """
    View function for the SLAM tutorial page.
    """
    return render(request, 'widgets/slam_buddy.html', {
        'title': 'SLAM Tutorial',
        'description': 'Interactive tutorial for Simultaneous Localization and Mapping (SLAM)',
    })


def ransac_buddy_view(request):
    """
    View function for the RANSAC tutorial page.
    Demonstrates RANSAC algorithm for point cloud matching and outlier rejection.
    """
    return render(request, 'widgets/ransac_buddy.html')

def multiview_geometry_view(request):
    """
    View function for the multi-view geometry tutorial page.
    Demonstrates epipolar geometry, fundamental matrix, and camera calibration.
    """
    context = {
        'title': 'Multi-View Geometry Tutorial',
    }
    return render(request, 'widgets/multiview_geometry.html', context)


def particle_filter_buddy_view(request):
    return render(request, 'widgets/particle_filter_buddy.html')

def loop_closure_buddy_view(request):
    """View function for loop closure tutorial"""
    return render(request, 'widgets/loop_closure_buddy.html')

def sensor_fusion_buddy(request):
    return render(request, 'widgets/sensor_fusion_buddy.html')

def point_cloud_buddy(request):
    return render(request, 'widgets/point_cloud_buddy.html')

def path_planning_buddy_view(request):
    """View function for path planning tutorial"""
    return render(request, 'widgets/path_planning_buddy.html')


def generate_curved_line():
    # Define points for the base ground line (slightly slanted)
    x_ground = np.linspace(0, 20, 100)
    y_ground = 0.1 * x_ground + 2  # Slight upward slope
    
    # Define points for the boulder bulge
    x_boulder = np.linspace(8, 12, 50)
    
    # Create elongated circular bulge
    boulder_height = 4
    boulder_width = 2
    y_boulder = y_ground[40:90] + boulder_height * np.sqrt(1 - ((x_boulder-10)/boulder_width)**2)
    
    # Smooth transition points
    x = np.concatenate([x_ground[:40], x_boulder, x_ground[90:]])
    y = np.concatenate([y_ground[:40], y_boulder, y_ground[90:]])
    
    return x, y

def sample_points_on_curve(x, y, num_points=300):
    # Create interpolation function
    curve = interp1d(x, y, kind='linear')
    
    # Generate random x coordinates
    x_random = np.random.uniform(min(x), max(x), num_points)
    x_random.sort()  # Sort to maintain curve order
    
    # Get corresponding y coordinates
    y_random = curve(x_random)
    
    return x_random, y_random

def ransac_demo_data(request):
    # Generate dense point sampling
    n_points = 1000  # Increased for denser sampling
    
    # Generate x coordinates
    x_coords = np.linspace(0, 100, 200)  # Base curve points
    
    # Create ground profile with slight slope
    base_ground = 10 + 0.05 * x_coords
    
    # Define the protruding boulder shape using a more circular profile
    boulder_center_x = 50
    boulder_radius = 15
    boulder_height = 35
    
    # Create circular boulder profile
    boulder_region = np.abs(x_coords - boulder_center_x) <= boulder_radius
    x_relative = x_coords[boulder_region] - boulder_center_x
    
    # Generate circular profile using arc formula
    boulder_profile = np.sqrt(boulder_radius**2 - x_relative**2)
    # Scale and shift the profile
    boulder_profile = boulder_profile * (boulder_height/boulder_radius)
    
    # Smooth connection to ground
    transition_width = 5
    left_edge = boulder_center_x - boulder_radius
    right_edge = boulder_center_x + boulder_radius
    
    # Create smooth transitions at edges
    left_transition = (x_coords >= left_edge - transition_width) & (x_coords < left_edge)
    right_transition = (x_coords > right_edge) & (x_coords <= right_edge + transition_width)
    
    # Combine ground and boulder
    y_coords = base_ground.copy()
    y_coords[boulder_region] = base_ground[boulder_region] + boulder_profile
    
    # Smooth transitions
    if np.any(left_transition):
        transition_x = (x_coords[left_transition] - (left_edge - transition_width)) / transition_width
        y_coords[left_transition] = base_ground[left_transition] + \
            (transition_x**2) * (y_coords[boulder_region][0] - base_ground[left_transition])
    
    if np.any(right_transition):
        transition_x = 1 - (x_coords[right_transition] - right_edge) / transition_width
        y_coords[right_transition] = base_ground[right_transition] + \
            (transition_x**2) * (y_coords[boulder_region][-1] - base_ground[right_transition])
    
    # Generate dense random sampling points
    x_random = np.random.uniform(0, 100, n_points)
    x_random.sort()
    
    # Interpolate to get base y values
    y_random = np.interp(x_random, x_coords, y_coords)
    
    # Add realistic noise to points
    noise_scale = 0.3  # Scale of the noise
    y_random += np.random.normal(0, noise_scale, n_points)
    
    # Add extra points near surface for density
    extra_points_x = []
    extra_points_y = []
    
    # Add dense surface points with higher density on boulder
    for i in range(len(x_random)):
        # Higher probability of extra points on boulder
        point_prob = 0.7 if abs(x_random[i] - boulder_center_x) <= boulder_radius else 0.4
        if np.random.random() < point_prob:
            num_extra = np.random.randint(2, 5)  # 2-4 extra points per location
            for _ in range(num_extra):
                x_offset = np.random.normal(0, 0.2)  # Small x variation
                y_offset = np.random.normal(0, 0.2)  # Small y variation
                extra_points_x.append(x_random[i] + x_offset)
                extra_points_y.append(y_random[i] + y_offset)
    
    # Combine original and extra points
    x_random = np.concatenate([x_random, np.array(extra_points_x)])
    y_random = np.concatenate([y_random, np.array(extra_points_y)])
    
    # Sort points by x coordinate for cleaner visualization
    sort_idx = np.argsort(x_random)
    x_random = x_random[sort_idx]
    y_random = y_random[sort_idx]
    
    return JsonResponse({
        'x_coords': x_coords.tolist(),
        'y_coords': y_coords.tolist(),
        'x_random': x_random.tolist(),
        'y_random': y_random.tolist()
    })

READINESS_IDS = {1: 'S27RDY1', 2: 'S27RDY2'}
READINESS_MINIMUM = {1: 60, 2: 70}
READINESS_URLS = {1: 'ses598_quiz', 2: 'ses598_quiz_part2'}
READINESS_TITLES = {1: 'Reading rover data', 2: 'Judging the evidence'}
LEGACY_QUIZ_TITLES = {1: 'Robotics fundamentals', 2: 'Tutorial concepts'}


def _completed_score(session, part):
    """The stored grade, not a reconstruction from today's answer key."""
    if not session.get(f'quiz_part{part}_completed'):
        return None
    try:
        score = float(session[f'quiz_part{part}_score'])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return score if 0 <= score <= 100 else None


def get_certificate_eligibility(request):
    part1, part2 = (_completed_score(request.session, part) for part in (1, 2))
    if part1 is None or part2 is None:
        return False, 0.0
    return (part1 >= READINESS_MINIMUM[1] and part2 >= READINESS_MINIMUM[2],
            part1 * 0.6 + part2 * 0.4)


def _quiz_email(session):
    email = session.get('quiz_email') or ''
    return '' if email == 'Anonymous' else email


def _date_label(date):
    if timezone.is_aware(date):
        date = timezone.localtime(date)
    return date.strftime('%Y-%m-%d %H:%M:%S %Z').strip()


@require_POST
def generate_certificate(request):
    """Issue a PDF for the completed attempt in this browser session only."""
    eligible, final_score = get_certificate_eligibility(request)
    if not eligible:
        return HttpResponse(
            'No qualifying result in this session. Complete Part 1 with at least '
            '60% and Part 2 with at least 70% to download the certificate.',
            content_type='text/plain; charset=utf-8', status=400,
        )

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle('SES 598: Autonomous Space Vehicles and AI - Readiness Certificate')
    width, height = letter
    pdf.setFillColorRGB(0.12, 0.17, 0.24)
    pdf.rect(0, height - 2*inch, width, 2*inch, stroke=0, fill=1)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont('Helvetica-Bold', 24)
    pdf.drawCentredString(width / 2, height - inch, 'Certificate of Completion')
    pdf.setFont('Helvetica', 15)
    pdf.drawCentredString(width / 2, height - 1.5*inch, 'SES 598: Autonomous Space Vehicles and AI')

    pdf.setFillColorRGB(0.12, 0.17, 0.24)
    pdf.drawString(inch, height - 3*inch, 'Completed both parts of the pre-enrollment readiness quiz:')
    pdf.setFont('Helvetica-Bold', 14)
    # Wrap even long, unbroken email addresses. Never put them in the filename.
    recipient = _quiz_email(request.session) or 'Anonymous participant'
    line = ''
    y = height - 3.5*inch
    for char in recipient:
        if pdf.stringWidth(line + char, 'Helvetica-Bold', 14) > width - 2*inch:
            pdf.drawString(inch, y, line)
            y -= 18
            line = ''
        line += char
    pdf.drawString(inch, y, line)

    pdf.setFont('Helvetica', 13)
    for part, weight in ((1, 60), (2, 40)):
        current = request.session.get(f'quiz_part{part}_version') == readiness.VERSION
        title = (READINESS_TITLES if current else LEGACY_QUIZ_TITLES)[part]
        score = _completed_score(request.session, part)
        pdf.drawString(inch, y - part*32, f'Part {part} - {title}: {score:g}% ({weight}% weight)')
    pdf.setFont('Helvetica-Bold', 15)
    pdf.drawString(inch, y - 110, f'Weighted score: {final_score:g}%')
    pdf.setFont('Helvetica', 12)
    completed = request.session.get('quiz_part2_completed_at')
    # Older sessions have scores, but did not record when Part 2 was finished.
    stamp = f'Quiz completed: {completed}' if completed else f'Certificate issued: {_date_label(timezone.now())}'
    pdf.drawString(inch, 2*inch, stamp)
    pdf.drawString(inch, 1.5*inch, 'DREAMS Laboratory - Arizona State University')
    pdf.showPage()
    pdf.save()

    response = HttpResponse(buffer.getvalue(), content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="SES598_Readiness_Certificate.pdf"'
    response['Cache-Control'] = 'private, no-store'
    return response


def _readiness_feedback(questions, answers):
    feedback = []
    for question in questions:
        chosen = answers.get(question['id'])
        labels = dict(question['options'])
        labels['0'] = 'Not sure yet'
        feedback.append({
            **question, 'is_correct': chosen == question['correct'],
            'chosen_label': labels.get(chosen, 'No answer'),
            'correct_label': labels[question['correct']],
        })
    return feedback


def _clear_readiness(session):
    # Also discard the per-question keys left by the original enrollment quiz.
    for key in list(session.keys()):
        if key == 'quiz_email' or key.startswith(('quiz_part1_', 'quiz_part2_')):
            del session[key]


def _save_readiness(request, part, answers, score, email):
    session = request.session
    prefix = f'quiz_part{part}_'
    # Group only the two parts of this attempt, without copying an authentication
    # session key (or a signed session cookie) into a submission.
    attempt_id = session.get('quiz_part1_attempt_id') if part == 2 else None
    attempt_id = attempt_id or uuid.uuid4().hex
    with transaction.atomic():
        submission = QuizSubmission.objects.create(
            quiz_id=READINESS_IDS[part], session_id=attempt_id, email=email or 'Anonymous',
            cv_score=None, slam_score=None, estimation_score=None,
            sensing_score=None, motion_score=None, neural_score=None,
            total_score=score, **answers,
        )
        if part == 1:
            _clear_readiness(session)
        session.update({
            'quiz_part1_attempt_id': attempt_id, 'quiz_email': email,
            'quiz_readiness_revision': str(submission.pk),
            prefix + 'version': readiness.VERSION, prefix + 'answers': answers,
            prefix + 'score': score, prefix + 'completed': True,
            prefix + 'completed_at': _date_label(submission.submission_date),
        })
        # With the portal's database sessions the row and its completion marker
        # commit together. SessionMiddleware will send the cookie on the redirect.
        session.save()


def _readiness_quiz(request, part):
    session = request.session
    part1_score = _completed_score(session, 1)
    if part == 2 and (part1_score is None or part1_score < READINESS_MINIMUM[1]):
        return redirect(READINESS_URLS[1])

    questions = readiness.PARTS[part]
    score = _completed_score(session, part)
    eligible, final_score = get_certificate_eligibility(request)
    context = {
        'part': part, 'questions': questions, 'question_version': readiness.VERSION,
        'attempt_revision': session.get('quiz_readiness_revision', 'new'),
        'email': _quiz_email(session), 'show_results': False, 'feedback': (),
        'score': score, 'passed': score is not None and score >= READINESS_MINIMUM[part],
        'part1_score': part1_score, 'eligible_for_certificate': eligible,
        'final_score': final_score, 'error': '',
    }
    if eligible:
        completed_at = session.get('quiz_part2_completed_at')
        context['completion_label'] = (
            'Completed: ' + completed_at if completed_at else
            'This earlier quiz did not record a completion date. The PDF will show its issue date.'
        )

    if request.method in ('GET', 'HEAD'):
        if score is not None and request.GET.get('retry') != '1':
            context['show_results'] = True
            prefix = f'quiz_part{part}_'
            answers = session.get(prefix + 'answers')
            if answers and session.get(prefix + 'version') == readiness.VERSION:
                context['feedback'] = _readiness_feedback(questions, answers)
        return render(request, 'ses598_readiness.html', context)

    if request.POST.get('question_version') != readiness.VERSION:
        # Even q1="1" can mean something different. Show fresh choices with none selected.
        context['error'] = 'The questions have changed. Please answer the current questions below.'
        return render(request, 'ses598_readiness.html', context, status=400)
    if request.POST.get('attempt_revision') != context['attempt_revision']:
        context['error'] = 'Another submission or restart changed this attempt. Your answers were not saved.'
        return render(request, 'ses598_readiness.html', context, status=409)

    email = context['email'] if part == 2 else request.POST.get('email', '').strip()
    context['email'] = email
    answers = {q['id']: request.POST.get(q['id'], '') for q in questions}
    context['questions'] = [{**q, 'selected': answers[q['id']]} for q in questions]
    for q in questions:
        if len(request.POST.getlist(q['id'])) != 1 or (
                answers[q['id']] != '0' and answers[q['id']] not in dict(q['options'])):
            context['error'] = 'Choose one answer for every question, including “Not sure yet” if needed.'
            return render(request, 'ses598_readiness.html', context, status=400)
    if part == 1 and email:
        try:
            QuizSubmission._meta.get_field('email').clean(email, None)
        except ValidationError:
            context['error'] = 'Enter a valid email address, or leave it blank to continue anonymously.'
            return render(request, 'ses598_readiness.html', context, status=400)

    score = 100 * sum(answers[q['id']] == q['correct'] for q in questions) / len(questions)
    try:
        _save_readiness(request, part, answers, score, email)
    except DatabaseError:
        logger.exception('Could not save SES 598 readiness part %s', part)
        context['error'] = 'Your submission could not be saved. Please try again.'
        return render(request, 'ses598_readiness.html', context, status=500)
    return redirect(READINESS_URLS[part])


@require_http_methods(['GET', 'HEAD', 'POST'])
def ses598_quiz(request):
    return _readiness_quiz(request, 1)


@require_http_methods(['GET', 'HEAD', 'POST'])
def ses598_quiz_part2(request):
    return _readiness_quiz(request, 2)


@require_POST
def reset_quiz(request):
    """Start over without changing submissions or other activities in this session."""
    _clear_readiness(request.session)
    request.session['quiz_readiness_revision'] = uuid.uuid4().hex
    return redirect('ses598_quiz')

# Learning outcomes for SES 598. In get_ses598_course_data(): data['outcomes_intro'] = OUTCOMES_INTRO,
# data['outcomes'] = OUTCOMES, data['outcomes_careers'] = OUTCOMES_CAREERS.
OUTCOMES_INTRO = 'By the end of the course, students will be able to:'

OUTCOMES = [
    {'title': 'Estimate state under uncertainty.',
     'text': 'Model dynamics and sensors, and build and tune Kalman and particle filters.'},
    {'title': 'Design feedback control.',
     'text': 'Compare PID, LQR and model predictive control, and know when constraints call for an optimizer.'},
    {'title': 'Recover pose and 3D structure from images.',
     'text': 'Apply camera models, PnP, structure from motion and SLAM, and state the accuracy of the result.'},
    {'title': 'Decide what to measure.',
     'text': 'Compare fixed and adaptive sampling policies at the same budget, and measure how well each predicts observations it did not see.'},
    {'title': 'Validate autonomy in digital twins.',
     'text': 'Test in simulation, grade against ground truth, and report failures as well as successes.'},
    {'title': 'Coordinate multiple vehicles and argue safety.',
     'text': 'Design decentralized strategies, and state what is assumed, measured and guaranteed.'},
    {'title': 'Train and evaluate a learned policy.',
     'text': 'Train a policy by imitation or policy search, apply domain randomization, and score it against a classical baseline on a held-out condition.'},
    {'title': 'Ship a working system.',
     'text': 'Build and test an end-to-end autonomous vehicle as a team, using ROS 2 and PX4, and document it in an individual report.'},
]

OUTCOMES_CAREERS = (
    'These are the skills behind roles in perception, state estimation, guidance, navigation and control (GNC), '
    'policy learning, simulation and autonomy software, practiced with ROS 2, PX4, Gazebo and Python.'
)


# Interstellar-docking thread for SES 598, set in the moonfall lunar-orbit twin: one thought experiment per module,
# in-class questions per week. 'answer' is the index of the correct option; the template shows it to staff only.
INTRO = (
    "Weekly thought experiment: <b>Interstellar docking</b>. The original Moonfall trials studied "
    "docking at spins of 5–15 deg/s. Each week uses that recorded mission to ask a different question "
    "about what the chaser can sense, estimate or control."
)

INTERSTELLAR = {
    'State estimation and Controls': {
        'thought_experiment': (
            "<b>Matching a spin, Endurance-style.</b> (w1) Which of the station's states does the camera "
            'measure, and which only the model reveals? (w2) Why does a chaser on the spin axis need no '
            'centripetal term, and when would a PD law need a QP instead? (w3) How far does it drift in one '
            'orbit if it stops thrusting?'
        ),
        'mcq': [
            {'week': 1, 'q': 'The filter tracks the station\'s spin phase and spin rate with a constant-rate model, but '
                             'each camera fix measures only the phase. Is the spin rate observable?',
             'options': ['No: it is never measured directly',
                         'Yes: successive phase measurements constrain it through the process model',
                         'Only with a gyro on the station',
                         'Only while three tags are in view'],
             'answer': 1},
            {'week': 1, 'q': 'Below 0.26 m the tags leave the camera\'s view and the filter coasts. During the coast '
                             'its position covariance:',
             'options': ['stays constant', 'grows', 'shrinks', 'drops to zero'],
             'answer': 1},
            {'week': 2, 'q': 'The chaser holds 1.5 m below the docking port, on the spin axis of a station turning at '
                             '10 deg/s. In the orbit frame, the acceleration it needs to stay matched with the port is:',
             'options': ['zero: a point on the spin axis does not move',
                         'about 0.046 m/s^2 toward the axis',
                         'about 0.26 m/s^2 sideways',
                         'about 0.046 m/s^2 away from the axis'],
             'answer': 0},
            {'week': 2, 'q': 'PX4 switches off any nozzle commanded below 2%, so the chaser\'s vertical thrust has a '
                             'dead band of about 0.08 N. With a PD gain Kp = 0.6 s^-2 on a 2 kg craft, the position '
                             'error the loop can sit at without firing is about:',
             'options': ['0.7 cm', '7 cm', '70 cm', 'zero: feedback removes it'],
             'answer': 1},
            {'week': 3, 'q': 'In the Clohessy-Wiltshire model, a small radial offset with zero relative velocity and no '
                             'thrust leads to:',
             'options': ['no motion', 'a secular along-track drift', 'decay, because of damping',
                         'purely radial oscillation'],
             'answer': 1},
            {'week': 3, 'q': 'The twin switches off gravity on both craft, but their simulated accelerometers still read '
                             '1 g, as on an air-bearing table. In real lunar orbit the accelerometers would read:',
             'options': ['1 g, the same', 'about 0 g, because the craft are in free fall',
                         '1/6 g, lunar gravity', 'the centripetal acceleration of the spin'],
             'answer': 1},
        ],
    },
    'Computer Vision and 3D Reconstruction': {
        'thought_experiment': (
            '<b>Three tags under a spinning plate.</b> (w4) Why can one planar tag give two poses, and why do '
            'three tags not? (w5) Why is tilt the worst-observed angle, and what does a 3.5 deg tilt error '
            'cost at the 1.5 m hold point?'
        ),
        'mcq': [
            {'week': 4, 'q': 'A 640 px wide pinhole camera with a 1.6 rad horizontal field of view has a focal length of '
                             'about:',
             'options': ['200 px', '311 px', '400 px', '640 px'],
             'answer': 1},
            {'week': 4, 'q': 'Pose from one square tag gives 8 measurements (4 corners) for 6 unknowns. Why is its '
                             'reprojection error a weak check?',
             'options': ['The tag is too small to measure',
                         'Only 2 constraints are redundant, so even a wrong (flipped) pose can reproject almost perfectly',
                         'Reprojection error ignores lens distortion',
                         'Corner detection is exact'],
             'answer': 1},
            {'week': 5, 'q': 'For a single face-on tag, which pose component is worst observed?',
             'options': ['rotation in the image plane (the spin phase)',
                         'lateral position',
                         'out-of-plane tilt, because it moves the corners only at second order (keystone)',
                         'range'],
             'answer': 2},
            {'week': 5, 'q': 'A 3.5 deg error in the estimated docking axis, seen from the 1.5 m hold point, moves the '
                             'inferred docking port sideways by about:',
             'options': ['1 cm', '4 cm', '9 cm', '35 cm'],
             'answer': 2},
        ],
    },
    'Scene Representation, View Synthesis, and Scene Analysis': {
        'thought_experiment': (
            '<b>What does the chaser need to know about the station?</b> Compare tags on a known plate with a '
            'CAD mesh, a NeRF or splat, and a learned keypoint net: which gives a usable covariance, survives '
            'lunar lighting, and works on a target with no tags?'
        ),
        'mcq': [
            {'week': 6, 'q': 'For a pose estimate that feeds a Kalman filter, the most important property of the '
                             'measurement is:',
             'options': ['photorealism', 'a usable uncertainty (covariance)', 'vertex count', 'colour fidelity'],
             'answer': 1},
            {'week': 6, 'q': 'A non-cooperative spacecraft has no fiducials but a known CAD model. The standard approach is:',
             'options': ['AprilTag PnP', 'matching edges or keypoints against the model (often learned on rendered images)',
                         'GPS', 'stereo depth only'],
             'answer': 1},
            {'week': 6, 'q': 'A pose network trained on synthetic renders fails on lab images under sun-like lighting '
                             'mainly because of:',
             'options': ['a different image resolution', 'a domain gap in appearance between training and test images',
                         'too many classes', 'the loss function'],
             'answer': 1},
        ],
    },
    'Sampling Strategies and Information Theory': {
        'thought_experiment': (
            '<b>When should the chaser look?</b> The side tag is readable for part of each turn, and the last '
            '9 cm are flown blind. What is a three-tag fix worth against a one-tag fix, and how would you '
            'choose the cameras to learn the spin rate fastest?'
        ),
        'mcq': [
            {'week': 7, 'q': 'For a linear-Gaussian measurement, the expected information gain about the state is:',
             'options': ['1/2 (log det P_prior - log det P_post)', 'the trace of the measurement noise',
                         'the measurement\'s magnitude', 'the number of pixels'],
             'answer': 0},
            {'week': 7, 'q': 'The chaser advances only while it sees the side tag, which faces it for about 40% of each '
                             'spin turn. If the station spins twice as fast, the approach takes:',
             'options': ['half as long', 'about the same time', 'twice as long', 'four times as long'],
             'answer': 1},
            {'week': 7, 'q': 'A wider lens sees the target more often but in fewer pixels. In information terms it trades:',
             'options': ['measurement rate against per-measurement precision', 'colour against depth',
                         'latency against bandwidth', 'nothing'],
             'answer': 0},
        ],
    },
    'Digital Twins, World Models and Mission Operations': {
        'thought_experiment': (
            '<b>Oracle debt.</b> The twin gives the chaser GPS, an accelerometer that reads 1 g, an ideal '
            'camera and a fixed sun. Name what replaces each in flight. One run docked on its estimate while '
            'the truth put it 7.7 cm off: what should flight software do about that?'
        ),
        'mcq': [
            {'week': 8, 'q': 'Why must the simulator\'s true poses grade an evaluation but never feed the controller?',
             'options': ['they are slow',
                         'it leaks information the vehicle would not have, so the score measures the simulator, not the vehicle',
                         'licensing', 'they are noisy'],
             'answer': 1},
            {'week': 8, 'q': 'The twin\'s autopilot fuses a simulated GPS, which does not exist in lunar orbit. A flight '
                             'design would instead use:',
             'options': ['a barometer',
                         'star-tracker attitude with IMU dead reckoning, and relative navigation from the camera',
                         'a magnetometer', 'nothing: GPS works at the Moon'],
             'answer': 1},
            {'week': 9, 'q': 'An air-bearing flat floor is true to orbit in ___, but limited to ___:',
             'options': ['lighting; 6-DOF', 'near-frictionless (undamped) motion; 3-DOF planar motion',
                         'buoyancy; 1-DOF', 'communication delay; 2-DOF'],
             'answer': 1},
            {'week': 9, 'q': 'Thirteen of thirteen dockings from the hold point succeeded, at spins of 5 to 15 deg/s. '
                             'The honest summary is:',
             'options': ['a 100% success rate', 'a demonstration over the tested conditions, not a reliability figure',
                         'a failure', 'proof the controller is safe'],
             'answer': 1},
        ],
    },
    'Active Perception and SLAM': {
        'thought_experiment': (
            '<b>Keep it in view, or back out.</b> The chaser is blind in a 47-58 deg handover and for the '
            'last 9 cm. Compare keeping the target in view (a constraint or a second camera) with bounding '
            'how long it may fly without it.'
        ),
        'mcq': [
            {'week': 10, 'q': 'The tags leave the image at 0.26 m stand-off, and the chaser closes at 4 cm/s to the '
                              'latch at 0.17 m. It flies blind for about:',
             'options': ['0.2 s', '2.2 s', '9 s', '22 s'],
             'answer': 1},
            {'week': 10, 'q': 'Which change most directly removes the blind coast?',
             'options': ['a faster PD loop',
                         'a small close-range tag inside the large one, or a camera on the probe axis',
                         'a higher camera frame rate', 'a larger latch envelope'],
             'answer': 1},
            {'week': 11, 'q': 'The main cost of perception-aware planning (keeping the target in view) is:',
             'options': ['none', 'a smaller feasible set: slower or longer trajectories', 'more sensor noise',
                         'a larger state'],
             'answer': 1},
        ],
    },
    'Policy Learning and Multi-Vehicle Coordination': {
        'thought_experiment': (
            '<b>Two craft agree on a frame.</b> What must the station tell the chaser, and what can the '
            'chaser sense? How does the problem change for a silent target such as debris, and what should '
            'the chaser do if the link drops mid-close?'
        ),
        'mcq': [
            {'week': 12, 'q': 'A rendezvous target is called cooperative when it:',
             'options': ['is large', 'supports the approach (fiducials or reflectors, attitude control, communication)',
                         'is in low orbit', 'is not rotating'],
             'answer': 1},
            {'week': 12, 'q': 'If the station stops spinning mid-dock without telling the chaser, a robust chaser should:',
             'options': ['keep matching the old spin rate',
                         'detect the change in its estimated spin rate and replan or back out',
                         'attach at once', 'switch off its thrusters'],
             'answer': 1},
            {'week': 13, 'q': 'Why does the language interface end in a deterministic parser over a skill registry, rather '
                              'than letting the language model send flight commands directly?',
             'options': ['parsers are faster',
                         'the command that flies is checked against known skills and their flown bounds, and the '
                         'operator confirms it',
                         'language models cannot produce text', 'the parser is more creative'],
             'answer': 1},
        ],
    },
    'Extreme Environment Operations': {
        'thought_experiment': (
            '<b>What does a guarantee guarantee?</b> A semidefinite program certifies a 3.0 s blind coast '
            'once small thrust commands are dithered; recomputed from the run flown with that bound, it '
            'certifies only 2.2 s. What is assumed, measured and certified, and where should a public course '
            'stop on capturing satellites that do not cooperate?'
        ),
        'mcq': [
            {'week': 14, 'q': 'An invariant ellipsoid {e : e\'Pe <= 1} for de/dt = Ae + Bw with |w| <= w_max guarantees:',
             'options': ['e stays inside for any disturbance',
                         'if e starts inside and the disturbance bound and model hold, e stays inside',
                         'e converges to zero', 'robustness to actuator saturation'],
             'answer': 1},
            {'week': 14, 'q': 'A nozzle cannot fire below 80 mN, but the controller asks for 10 mN. A first-order '
                              'sigma-delta modulator at 50 Hz delivers:',
             'options': ['nothing, as before', 'an 80 mN pulse about one tick in eight, so the mean is right',
                         '10 mN continuously', 'an 80 mN pulse every tick'],
             'answer': 1},
            {'week': 15, 'q': 'The tube LMI is solved with a line search over the multiplier alpha because:',
             'options': ['for fixed alpha the condition is an LMI (convex) in Q; jointly in (alpha, Q) it is bilinear',
                         'alpha must be an integer', 'the solver requires it', 'it makes the tube larger'],
             'answer': 0},
            {'week': 15, 'q': 'Which capability is most clearly dual-use in the export-control sense?',
             'options': ['cooperative docking with a space station',
                         'autonomous approach and capture of a non-cooperative satellite',
                         'Kalman filtering', 'view synthesis'],
             'answer': 1},
        ],
    },
}


def add_interstellar(modules):
    """Attach thought_experiment and mcq to each module by title; returns modules."""
    for m in modules:
        m.update(INTERSTELLAR.get(m['title'], {}))
    return modules


# Worlds for the SES 598 thought experiments: each module's interstellar item (cis-lunar orbit) is followed by a
# moonbase item (the lunar south pole twin). The Earth worlds (Bishop Fault Scarp, Kiwanis Lake) show their missions
# here; their weekly thought experiments come later.
WORLDS_INTRO = (
    "The eight modules cover 15 teaching weeks, with Tuesday and Thursday classes from January 12 to April 29. "
    "Spring break (March 7–14) falls between teaching weeks 8 and 9; there are no class meetings during break. "
    "Each module pairs class work with thought experiments in lunar orbit and at the lunar south pole. "
    'See <a href="#deliverables">deliverables</a> for what to submit.'
)

WORLDS = [
    {'name': 'Moonbase', 'place': 'lunar south pole',
     'mission': ('<b>South pole moonbase survey.</b> A rover carries the moonfall hopper across the Shackleton - '
                 'de Gerlache ridge, on LOLA terrain at 1.62 m/s<sup>2</sup> with the sun 1.5 deg above the '
                 'horizon, to the DeepGIS lunar base. The hopper surveys the base from a 65 m ring and lands back '
                 'on the parked rover.'),
     'video': '/static/dreams/images/ses598/ses598_moonbase.mp4',
     'poster': '/static/dreams/images/ses598/ses598_moonbase_poster.jpg', 'width': 1280, 'height': 740,
     'alt': ('A rover drives to a lunar base while a hopper lifts off its back, circles the base and lands on the '
             'rover again; Gazebo view beside the AR HUD with both vehicles\' cameras'),
     'caption': ('One mission, asked for in the chat as &ldquo;execute south pole moonbase mission&rdquo;, at '
                 '3&ndash;12&times; speed; Gazebo beside the AR HUD. Navigation is still Gazebo truth: the '
                 'vision version is open work.'),
     'link': 'https://github.com/DREAMS-lab/digital-twins/tree/main/lunar_south_pole',
     'link_text': 'twin'},
    {'name': 'Cis-lunar orbit', 'place': '100 km lunar orbit',
     'mission': ('<b>Interstellar-themed docking.</b> The chaser uses cameras to match the spin of a station and dock. '
                 'The original trials from the hold point tested spins of 5–15 deg/s. In a separate +100 deg/s '
                 'demonstration, the chaser de-spun the docked pair and moved it 10 m along-track and 1 m radially outward.'),
     'gif': '/static/dreams/images/ses598/ses598_moonfall_banner.gif',
     'poster': '/static/dreams/images/ses598/ses598_moonfall_poster.jpg', 'width': 960, 'height': 294,
     'alt': ("A small spacecraft finds a spinning station by its tags, moves under its docking port, matches the "
             "spin and docks; Gazebo view beside the chaser's camera HUD"),
     'caption': ('Docking with PX4 in the loop, shown at 4&ndash;8&times; speed '
                 '(<a href="https://github.com/DREAMS-lab/digital-twins/blob/main/moonfall/media/moonfall_realtime.mp4">real-time run</a>). '
                 'The later <a href="https://github.com/DREAMS-lab/digital-twins/blob/main/moonfall/POST_DOCK.md">post-dock flight notes</a> '
                 'explain how the attached pair moved using onboard odometry and measured thrust, and where repeat trials failed.'),
     'link': 'https://github.com/DREAMS-lab/digital-twins/blob/main/papers/moonfall-techreport/moonfall_techreport.pdf',
     'link_text': 'tech report'},
    {'name': 'Bishop Fault Scarp, CA', 'place': '',
     'mission': ('<b>One sentence, two vehicles.</b> &ldquo;kestrel, do a 50x50m survey and land on badger, while '
                 'earth rover explores for 10 mins&rdquo; becomes a four-step plan for a stock PX4 quadrotor and '
                 'the Earth Rover, from a symbolic planner. Three of five flights of the sentence completed.'),
     'video': '/static/dreams/images/ses598/ses598_locutus.mp4',
     'poster': '/static/dreams/images/ses598/ses598_locutus_poster.jpg', 'width': 1280, 'height': 896,
     'alt': 'Camera fly-around of the Bishop fault scarp world with the kestrel quadrotor and the badger rover',
     'caption': ('A fly-around of the world, the kestrel quadrotor and the badger rover '
                 '(<a href="https://github.com/DREAMS-lab/digital-twins/tree/main/kestrel">twin</a>).'),
     'link': '#report-substrate', 'link_text': 'tech report'},
    {'name': 'Kiwanis Lake', 'place': 'Tempe, Arizona',
     'mission': ('<b><a href="https://github.com/Earth-Innovation-Hub/CoRAL" target="_blank" rel="noopener">CoRAL</a> joint mission.</b> The otter_k surface vehicle carries the xudrone underwater vehicle '
                 'docked under its hull. Asked for in the chat as &ldquo;xudrone, undock and fly through hoop and '
                 'rendezvous with otter_k&rdquo;, the AUV undocks, searches, passes the hoop, meets the boat and '
                 'docks again.'),
     'video': '/static/dreams/images/ses598/ses598_kiwanis.mp4',
     'poster': '/static/dreams/images/ses598/ses598_kiwanis_poster.jpg', 'width': 1280, 'height': 782,
     'alt': ("An underwater vehicle undocks from a surface vehicle, searches the lake bed, passes a hoop and "
             "docks again; Gazebo view beside the AUV's camera HUD"),
     'caption': ("Gazebo beside the AUV's camera HUD "
                 '(<a href="https://github.com/DREAMS-lab/digital-twins/tree/main/udrone">twin</a>).'),
     'link': '#report-coral', 'link_text': 'draft paper'},
]

WORLDS_LATER = 'Bishop Fault Scarp and Kiwanis Lake are Earth analogues. Their recorded missions provide comparisons for the two lunar thought experiments.'

DT_REPO = 'https://github.com/DREAMS-lab/digital-twins'
DEEPGIS_REPO = 'https://github.com/DREAMS-lab/deepgis/blob/master/manuscripts'

# The lab's own reports and twins, in Resources; MODULE_LAB points each module's sidebar at them.
LAB_REPORTS = [
    {'key': 'deepgis', 'title': 'DeepGIS: A Geospatial Mission Operations System with a Spatiotemporal World Model',
     'venue': 'DeepGIS technical report, December 2026',
     'what': 'The operations side: the world model, the AI pilot, labelling and mission operations on the globe.',
     'url': DEEPGIS_REPO + '/deepgis-techreport/deepgis_techreport.pdf'},
    {'key': 'substrate', 'title': 'DREAMS: A Multi-Agent Physical AI Substrate for Missions Across Digital Twin Worlds',
     'venue': 'DREAMS Lab technical report, December 2026',
     'what': ('The vehicle side: one registry and command set across the worlds, a rover that maps and explores '
              'on command, and one sentence planned and flown by a quadrotor and a rover.'),
     'url': DEEPGIS_REPO + '/dreams-substrate-techreport/dreams_substrate_techreport.pdf'},
    {'key': 'tempe', 'title': 'Experiments on the DeepGIS World Model of Tempe, Arizona',
     'venue': 'DeepGIS technical report, November 2026',
     'what': ('Land use, detector repeatability, rover field readings, maps for adaptive sampling and a fused '
              'map of a real city.'),
     'url': DEEPGIS_REPO + '/tempe-experiments-techreport/tempe_experiments_techreport.pdf'},
    {'key': 'moonfall', 'title': 'Moonfall-Dreams: A Lunar-Orbit Digital Twin for Vision-Guided Axial Docking with a Spinning Target',
     'venue': 'Earth Innovation Hub / DREAMS Lab technical report',
     'what': 'Twin design, dynamics, the perception-action loop, the approach and operations of the cis-lunar docking world.',
     'url': DT_REPO + '/blob/main/papers/moonfall-techreport/moonfall_techreport.pdf'},
    {'key': 'coral', 'title': 'CoRAL: Language-Specified Joint Missions of an Autonomous Surface Vehicle and an Autonomous Underwater Vehicle',
     'venue': 'Earth Innovation Hub / DREAMS Lab, draft paper',
     'what': 'A spoken joint mission for a boat and an underwater vehicle in the Kiwanis Lake twin, with docking under a spinning boat.',
     'url': DT_REPO + '/blob/main/papers/coral-preprint/coral_kiwanis.pdf'},
]

LAB_TWINS = [
    {'title': 'Bishop Fault Scarp: kestrel', 'what': 'Stock PX4 x500 quadrotor with a gimbal camera, on the Bishop fault scarp.',
     'url': DT_REPO + '/tree/main/kestrel'},
    {'title': 'Bishop Fault Scarp: badger', 'what': 'The Earth Rover trike with lidar SLAM, sharing the Bishop scarp world with kestrel.',
     'url': DT_REPO + '/tree/main/badger'},
    {'title': 'Kiwanis Lake: otter_k and xudrone', 'what': 'The CoRAL pair: a surface vehicle and the underwater vehicle docked under it.',
     'url': DT_REPO + '/tree/main/udrone'},
    {'title': 'Moonbase: lunar south pole', 'what': 'A rover and the moonfall hopper on LOLA terrain at the Shackleton - de Gerlache ridge.',
     'url': DT_REPO + '/tree/main/lunar_south_pole'},
    {'title': 'Cis-lunar orbit: moonfall', 'what': 'A chaser that docks with a spinning station in 100 km lunar orbit, using its cameras.',
     'url': DT_REPO + '/tree/main/moonfall'},
    {'title': 'Twin builder', 'what': 'On-demand session twins built from a place on the DeepGIS globe.',
     'url': DT_REPO + '/tree/main/twin_builder'},
]

_RESULTS = DT_REPO + '/tree/main/udrone/experiments/results'
MODULE_LAB = {
    'State estimation and Controls': [
        ('Moonfall docking report', '#report-moonfall'),
        ('CoRAL spin dock under a spinning boat: flights', _RESULTS + '/interstellar_docking_20261205'),
    ],
    'Computer Vision and 3D Reconstruction': [
        ('CoRAL spin dock guided by the up camera: flights', _RESULTS + '/interstellar_vision_20261205'),
        ('Moonfall report: tag perception', '#report-moonfall'),
    ],
    'Scene Representation, View Synthesis, and Scene Analysis': [
        ('Tempe world model experiments', '#report-tempe'),
    ],
    'Sampling Strategies and Information Theory': [
        ('Tempe report: maps for adaptive sampling', '#report-tempe'),
    ],
    'Digital Twins, World Models and Mission Operations': [
        ('DREAMS substrate report', '#report-substrate'),
        ('The lab digital twins', '#twins'),
    ],
    'Active Perception and SLAM': [
        ('Substrate report: a rover that maps and explores', '#report-substrate'),
    ],
    'Policy Learning and Multi-Vehicle Coordination': [
        ('Substrate report: one sentence, two vehicles', '#report-substrate'),
        ('CoRAL: a boat and an underwater vehicle', '#report-coral'),
    ],
    'Extreme Environment Operations': [
        ('Lunar south pole twin', DT_REPO + '/tree/main/lunar_south_pole'),
        ('Moonfall lunar-orbit report', '#report-moonfall'),
    ],
}

MOONBASE = {
    'State estimation and Controls': (
        '<b>Driving on a sixth of a g.</b> (w1) Both vehicles fuse only an external pose: what does the rover '
        'lose if it comes from lidar SLAM at a few hertz? (w2) At 1 m/s the rover slid in turns, so it is capped '
        'at 0.6 m/s: why does lunar gravity tighten that limit? (w3) What does the hopper\'s hover thrust carry?'
    ),
    'Computer Vision and 3D Reconstruction': (
        '<b>Seeing at a 1.5 deg sun.</b> Shadows are long and black, and more than half the site is in shadow. '
        '(w4) What does stereo matching do inside a shadow, or on smooth regolith? (w5) At 65 m, what does one '
        'pixel of the hopper\'s 1.2 rad, 640 px camera span on the base?'
    ),
    'Scene Representation, View Synthesis, and Scene Analysis': (
        '<b>A map two vehicles can share.</b> The rover keeps an elevation grid; the hopper sees the same ground '
        'from 20 m up. Which representation lets the hopper\'s survey improve the rover\'s next drive: a height '
        'grid, a mesh, a splat, or a scene graph of the base\'s modules?'
    ),
    'Sampling Strategies and Information Theory': (
        '<b>Where should the hopper look?</b> The survey flies 12 evenly spaced points round the base. With a '
        'propellant budget and half the base in shadow, how would you choose the views instead, and what must a '
        'view add to be worth a hop?'
    ),
    'Digital Twins, World Models and Mission Operations': (
        '<b>A base the map remembers.</b> Turn the hopper\'s 12 survey views into a scene graph of the base: '
        'modules, airlock, arrays, apron. Which relations does one view settle, and which need several? If the '
        'next survey misses an array, when should the world model doubt the array rather than the shadow?'
    ),
    'Active Perception and SLAM': (
        '<b>When SLAM runs backwards.</b> On smooth regolith the rover\'s lidar odometry moved 1.6 m the wrong '
        'way while the truth drove forward. Why do flat, repetitive scenes make ICP degenerate, and what could '
        'the rover do to stay observable?'
    ),
    'Policy Learning and Multi-Vehicle Coordination': (
        '<b>Landing on a rover.</b> The hopper returns to the rover\'s pad once the rover parks. What must the '
        'two share to land on a rover that is still driving, and who decides when the hopper is low on '
        'propellant and the rover is late?'
    ),
    'Extreme Environment Operations': (
        '<b>Where the sun skims the horizon.</b> Permanently shadowed craters stay near 40 K. What fails first '
        'when a rover loses the sun: power, heat, cameras or the link? How would you bound the risk of a '
        'traverse that crosses a shadow?'
    ),
}


def add_worlds(modules):
    """Each module's thought experiments, one per world (cis-lunar orbit first, then the moonbase)."""
    for m in modules:
        items = [('Cis-lunar orbit', m.get('thought_experiment')), ('Moonbase', MOONBASE.get(m['title']))]
        m['thought_experiments'] = [{'world': w, 'text': t} for w, t in items if t]
        m['lab'] = [{'text': t, 'url': u, 'external': not u.startswith('#')} for t, u in MODULE_LAB.get(m['title'], [])]
    return modules


# Suggested final projects: (project, twin, classical baseline, held-out test, starter). Same list as the syllabus PDF.
SUGGESTED_PROJECTS = [
    ('Clone the spin-dock controller from logged docking episodes', 'Kiwanis Lake',
     'Optimization-based dock planner', 'A spin rate or direction not in the logs', 'Episode logs'),
    ('Learn a correction on top of the classical rendezvous setpoints', 'Kiwanis Lake',
     'Classical rendezvous guidance', 'A boat speed not used in training', 'Code provided'),
    ('Policy search for the hoop fly-through, scored with a paired test', 'Kiwanis Lake',
     'Shipped search planner', 'Starting poses not used in training', 'Code provided'),
    ('Train on a simplified model with domain randomization, then test in the full simulator', 'Kiwanis Lake',
     'The same policy trained without randomization', 'The full-simulator run', 'Partial'),
    ('Learned next-view policy for the scarp survey', 'Bishop Fault Scarp',
     'Lawnmower and information-gain routes', 'A section of scarp not used in training', 'None'),
    ('Learned wheel-slip model inside rover model predictive control', 'Moonbase',
     'Control with the nominal model', 'A slope not used in training', 'None'),
    ('Learned correction to model predictive control for rendezvous and docking', 'Cis-lunar orbit',
     'Model predictive control solved as a quadratic program', 'Starting positions not used in training', 'None'),
    ('Language-to-mission planning with human confirmation', 'Any, through DeepGIS',
     'Hand-written mission plan', 'Instructions not seen during development', 'None'),
]


# In-person and online arrangements: (topic, in-person students, online certificate students). Same table as the syllabus PDF.
WAYS_TO_TAKE = [
    ('Lectures', 'Attend in ISTB4 296.', 'Join the live stream, or watch the recording within one week.'),
    ('Assignments', 'Six assignments, run in digital twins or on a personal computer.',
     "The same six assignments, done on the student's own computer and in the browser-based digital twins."),
    ('Vehicle hardware', 'Supervised sessions with lab rovers and drones.',
     'Hardware sessions are streamed and recorded when possible. All required work can be done in simulation. '
     'Hardware is not required.'),
    ('Participation and quizzes', 'Weekly thought experiment and short quizzes, in class.',
     'The same thought experiment and quizzes, completed on Canvas within one week of the lecture.'),
    ('Team projects', 'Teams of in-person students, or mixed teams.',
     'Online-only teams or mixed teams. Team meetings are held by video call.'),
    ('Final demonstration', 'Live in class in the final week (target April 29).',
     'Live by video call during class time, or a recorded demonstration with a live question period.'),
    ('Viva voce', 'In person, with the midterm and final projects.',
     "By live video call, scheduled around the student's time zone."),
]


def get_ses598_course_data():
    data = {
        'course_info': {
            'title': 'SES 598: Autonomous Space Vehicles and AI',
            'semester': [
                'Spring 2027',
            ],
            'meeting_times': 'Tu/Th 10:30-11:45am',
            'class_number': '39591',
            'location': 'ISTB4 296, ASU Tempe campus',
            'online_section': 'Live stream and recordings; section number to be announced',
            'instructor': 'Dr. Jnaneshwar Das',
            'office_hours': 'TBD',
            'contact': 'jdas5@asu.edu',
            'description': ('This course introduces physical AI for autonomous space vehicles: machines that sense, decide '
                            'and act in the physical world, for space science and Earth observation. The focus is on '
                            'vehicles that must navigate without GPS and rely on what their cameras see. Students design '
                            'a survey route, control a vehicle along it, estimate its motion from images, and decide '
                            'where to measure next, across ground rovers, aerial drones, aquatic vehicles and spacecraft. '
                            'Hands-on work uses real vehicles and their digital twins in the '
                            '<a href="https://dreams-lab.github.io/#assets" target="_blank" rel="noopener">DREAMS Laboratory</a>. '
                            'A recurring experiment asks whether a policy that learns from its observations can beat a '
                            'fixed plan on the same budget. Teams finish by making one change to an end-to-end autonomous '
                            'system and testing it against a baseline.'),
            'quiz_info': 'Try the Autonomous Space Vehicles and AI Proficiency Quiz!'
        },
        'prerequisites': [
            {'category': 'Mathematics', 'requirement': 'Linear algebra (vectors, matrices, eigenvalues), calculus (derivatives, gradients), and probability theory (Bayes rule, distributions)'},
            {'category': 'Programming', 'requirement': 'Strong Python programming skills with experience in scientific computing libraries (NumPy, SciPy, PyTorch/TensorFlow)'},
            {'category': 'Computer Vision', 'requirement': 'Basic understanding of image processing, feature detection, and geometric transformations'},
            {'category': 'Computing Systems', 'requirement': 'Experience with Linux/Unix systems, version control (Git), and command-line tools'},
            {'category': 'Recommended', 'requirement': 'Prior exposure to ROS. A self-paced ROS 2 setup tutorial is posted in week 1.'},
            {'category': 'Required Software', 'requirement': 'Students must have a computer capable of running Linux and processing 3D graphics'}
        ],
        'recommended_papers': {
            'Scene Representation and View Synthesis': [
                {
                    'title': 'Gaussian Splatting SLAM',
                    'authors': 'Matsuki, H., Murai, R., Kelly, P.H.J., Davison, A.J.',
                    'venue': 'CVPR 2024',
                    'url': 'https://openaccess.thecvf.com/content/CVPR2024/papers/Matsuki_Gaussian_Splatting_SLAM_CVPR_2024_paper.pdf',
                    'citation': '@InProceedings{Matsuki_2024_CVPR, author = {Matsuki, Hidenobu and Murai, Riku and Kelly, Paul H.J. and Davison, Andrew J.}, title = {Gaussian Splatting SLAM}, booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, month = {June}, year = {2024}, pages = {18039-18048} }'
                },
                {
                    'title': 'NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis',
                    'authors': 'Mildenhall, B., Srinivasan, P.P., Tancik, M., Barron, J.T., Ramamoorthi, R., Ng, R.',
                    'venue': 'Communications of the ACM 2021',
                    'url': 'https://dl.acm.org/doi/abs/10.1145/3503250'
                },
                {
                    'title': 'Diffusion Models in Vision: A Survey',
                    'authors': 'Croitoru, F.A., Hondru, V., Ionescu, R.T., Shah, M.',
                    'venue': 'IEEE TPAMI 2023',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/10081412'
                },
                {
                    'title': 'PIN-SLAM: LiDAR SLAM Using a Point-Based Implicit Neural Representation for Achieving Global Map Consistency',
                    'authors': 'Pan, Y., Zhong, X., Wiesmann, L., Posewsky, T., Behley, J., Stachniss, C.',
                    'venue': 'IEEE Transactions on Robotics 2024',
                    'url': 'https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/pan2024tro.pdf'
                }
            ],
            'Active Perception and SLAM': [
                {
                    'title': 'Structure-Invariant Range-Visual-Inertial Odometry',
                    'authors': 'Alberico, I., Delaune, J., Cioffi, G., Scaramuzza, D.',
                    'venue': 'IROS 2024',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/10801775'
                },
                {
                    'title': 'Receding Horizon "Next-Best-View" Planner for 3D Exploration',
                    'authors': 'Bircher, A., Kamel, M., Alexis, K., Oleynikova, H., Siegwart, R.',
                    'venue': 'ICRA 2016',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/7487281'
                },
                {
                    'title': 'Active Semantic Mapping and Pose Graph Spectral Analysis for Robot Exploration',
                    'authors': 'Zhang, R., Bong, H.M., Beltrame, G.',
                    'venue': 'IROS 2024',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/10802821'
                },
                {
                    'title': 'Ultimate SLAM? Combining Events, Images, and IMU for Robust Visual SLAM in HDR and High-Speed Scenarios',
                    'authors': 'Vidal, A.R., Rebecq, H., Horstschaefer, T., Scaramuzza, D.',
                    'venue': 'IEEE Robotics and Automation Letters 2018',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/8258997'
                },
                {
                    'title': 'Data-Efficient Collaborative Decentralized Thermal-Inertial Odometry',
                    'authors': 'Polizzi, V., Hewitt, R., Hidalgo-Carrió, J., Delaune, J., Scaramuzza, D.',
                    'venue': 'IEEE Robotics and Automation Letters 2022',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/9844233'
                }
            ],
            'Extreme Environment Operations': [
                {
                    'title': 'Autonomous robotics is driving Perseverance rover\'s progress on Mars',
                    'authors': 'Verma, V., et al.',
                    'venue': 'Science Robotics 2023',
                    'url': 'https://www.science.org/doi/full/10.1126/scirobotics.adi3099'
                },
                {
                    'title': 'Precise pose estimation of the NASA Mars 2020 Perseverance rover through a stereo-vision-based approach',
                    'authors': 'Andolfo, S., Petricca, F., Genova, A.',
                    'venue': 'Journal of Field Robotics 2023',
                    'url': 'https://onlinelibrary.wiley.com/doi/epdf/10.1002/rob.22138'
                },
                {
                    'title': 'Ingenuity Mars Helicopter: From Technology Demonstration to Extraterrestrial Scout',
                    'authors': 'Tzanetos, T., et al.',
                    'venue': 'IEEE Aerospace Conference 2022',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/9843428'
                }
            ],
            'Sampling Strategies and Information Theory': [
                {
                    'title': 'Data-driven robotic sampling for marine ecosystem monitoring',
                    'authors': 'Das, J., Py, F., Harvey, J.B.J., Ryan, J.P., Gellene, A., Graham, R., Caron, D.A., Rajan, K., Sukhatme, G.S.',
                    'venue': 'International Journal of Robotics Research 2015',
                    'url': 'https://journals.sagepub.com/doi/full/10.1177/0278364915587723'
                },
                {
                    'title': 'A 3D drizzle algorithm for JWST and practical application to the MIRI Medium Resolution Spectrometer',
                    'authors': 'Law, D.D., et al.',
                    'venue': 'The Astronomical Journal 2023',
                    'url': 'https://iopscience.iop.org/article/10.3847/1538-3881/acdddc/pdf'
                },
                {
                    'title': 'An information-theoretic approach to optimize JWST observations and retrievals of transiting exoplanet atmospheres',
                    'authors': 'Howe, A.R., Burrows, A., Deming, D.',
                    'venue': 'The Astrophysical Journal 2017',
                    'url': 'https://iopscience.iop.org/article/10.3847/1538-4357/835/1/96/pdf'
                }
            ],
            'Multi-Vehicle Coordination': [
                {
                    'title': 'Distributed exploration in multi-armed bandits',
                    'authors': 'Hillel, E., Karnin, Z.S., Koren, T., Lempel, R., Somekh, O.',
                    'venue': 'NeurIPS 2013',
                    'url': 'https://proceedings.neurips.cc/paper_files/paper/2013/file/598b3e71ec378bd83e0a727608b5db01-Paper.pdf'
                },
                {
                    'title': 'Decentralized cooperative stochastic bandits',
                    'authors': 'Martínez-Rubio, D., Kanade, V., Rebeschini, P.',
                    'venue': 'NeurIPS 2019',
                    'url': 'https://proceedings.neurips.cc/paper/2019/file/85353d3b2f39b9c9b5ee3576578c04b7-Paper.pdf'
                }
            ],
            'Digital Twins, World Models and Mission Operations': [
                {
                    'title': 'Virtual Shake Robot: Simulating Dynamics of Precariously Balanced Rocks for Overturning and Large-displacement Processes',
                    'authors': 'Chen, Z., Arrowsmith, R., Das, J., Wittich, C., Madugo, C., Kottke, A.',
                    'venue': 'Seismica 2024',
                    'url': 'https://seismica.library.mcgill.ca/article/view/692',
                    'citation': '@article{chen2024virtual, title={Virtual Shake Robot: Simulating Dynamics of Precariously Balanced Rocks for Overturning and Large-displacement Processes}, author={Chen, Z. and Arrowsmith, R. and Das, J. and Wittich, C. and Madugo, C. and Kottke, A.}, journal={Seismica}, volume={3}, number={1}, year={2024}, doi={10.26443/seismica.v3i1.692}}'
                },
                {
                    'title': 'DeepGIS: A Geospatial Mission Operations System with a Spatiotemporal World Model',
                    'authors': 'Das, J.',
                    'venue': 'DeepGIS technical report, 2026',
                    'url': 'https://github.com/DREAMS-lab/deepgis/blob/master/manuscripts/deepgis-techreport/deepgis_techreport.pdf'
                },
                {
                    'title': 'OpenUAV Cloud Testbed: a Collaborative Design Studio for Field Robotics',
                    'authors': 'Anand, H., Rees, S.A., Chen, Z., Jose, A., Bearman, S., Antervedi, P., Das, J.',
                    'venue': 'IEEE CASE 2021',
                    'url': 'https://arxiv.org/abs/1910.00739'
                },
                {
                    'title': 'The Digital Twin Paradigm for Future NASA and U.S. Air Force Vehicles',
                    'authors': 'Glaessgen, E.H., Stargel, D.S.',
                    'venue': 'AIAA SDM Conference 2012',
                    'url': 'https://ntrs.nasa.gov/citations/20120008178'
                },
                {
                    'title': '3D Scene Graph: A Structure for Unified Semantics, 3D Space, and Camera',
                    'authors': 'Armeni, I., He, Z.-Y., Gwak, J., Zamir, A.R., Fischer, M., Malik, J., Savarese, S.',
                    'venue': 'ICCV 2019',
                    'url': 'https://arxiv.org/abs/1910.02527'
                },
                {
                    'title': 'Hydra: A Real-time Spatial Perception System for 3D Scene Graph Construction and Optimization',
                    'authors': 'Hughes, N., Chang, Y., Carlone, L.',
                    'venue': 'RSS 2022',
                    'url': 'https://arxiv.org/abs/2201.13360'
                },
                {
                    'title': 'World Models',
                    'authors': 'Ha, D., Schmidhuber, J.',
                    'venue': 'arXiv 2018 (NeurIPS 2018 as Recurrent World Models Facilitate Policy Evolution)',
                    'url': 'https://arxiv.org/abs/1803.10122'
                },
                {
                    'title': 'Cosmos World Foundation Model Platform for Physical AI',
                    'authors': 'NVIDIA',
                    'venue': 'arXiv 2025',
                    'url': 'https://arxiv.org/abs/2501.03575'
                }
            ],
            'Control and Planning': [
                {
                    'title': 'Model Predictive Contouring Control for Time-Optimal Quadrotor Flight',
                    'authors': 'Romero, A., Sun, S., Foehn, P., Scaramuzza, D.',
                    'venue': 'IEEE Transactions on Robotics 2022',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/9802523'
                },
                {
                    'title': 'Assessment of the Mars 2020 Entry, Descent, and Landing Simulation',
                    'authors': 'Way, D.W., Dutta, S., Zumwalt, C.H., Blette, D.J.',
                    'venue': 'AIAA SciTech 2022',
                    'url': 'https://ntrs.nasa.gov/api/citations/20210024480/downloads/Mars2020_Flight_Mechanics_Simulation_Paper_v3.pdf'
                },
                {
                    'title': 'Psyche Mission System Level Guidance, Navigation, and Control Off-Nominal Testing',
                    'authors': 'Arthur, P., Navarro, J., Sover, K., Sternberg, D., Twu, P.',
                    'venue': 'IEEE Aerospace Conference 2024',
                    'url': 'https://ieeexplore.ieee.org/document/10521063'
                }
            ],
            'Computer Vision and 3D Reconstruction': [
                {
                    'title': 'DUSt3R: Geometric 3D Vision Made Easy',
                    'authors': 'Wang, S., Leroy, V., Cabon, Y., Chidlovskii, B., Revaud, J.',
                    'venue': 'CVPR 2024',
                    'url': 'https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_DUSt3R_Geometric_3D_Vision_Made_Easy_CVPR_2024_paper.pdf'
                },
                {
                    'title': 'Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age',
                    'authors': 'Cadena, C., et al.',
                    'venue': 'IEEE Transactions on Robotics 2016',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/7747236'
                },
                {
                    'title': 'Structure-From-Motion Revisited',
                    'authors': 'Schonberger, J.L., Frahm, J.M.',
                    'venue': 'CVPR 2016',
                    'url': 'https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf'
                },
                {
                    'title': 'ORB-SLAM: A Versatile and Accurate Monocular SLAM System',
                    'authors': 'Mur-Artal, R., Montiel, J.M.M., Tardós, J.D.',
                    'venue': 'IEEE Transactions on Robotics 2015',
                    'url': 'https://ieeexplore.ieee.org/abstract/document/7219438'
                }
            ]
        },
        'modules': [
            {
                'week': '1-3 (Jan 12–28)',
                'title': 'State estimation and Controls',
                'topics': [
                    'Least squares and maximum likelihood estimation (MLE)',
                    'State space models and linear dynamical systems',
                    'State-estimation with Kalman and particle filters',
                    'PID control, linear quadratic regulator (LQR), and model predictive control (MPC) with quadratic programming',
                    'Entry descent and landing (EDL), guidance navigation and control (GNC), and attitude determination and control system (ADCS)'
                ],
                'assignment': ('A1: Build a first-order ROS 2 lawnmower navigator. Document the waypoints, settings '
                               'and recorded path so the route can be rerun as a baseline, and run a Kalman filter on '
                               'its tracking data (due Feb 2, 2027). A ROS 2 setup tutorial is posted in week 1. '
                               'Start A2 here: design an LQR controller to balance a cart-pole (due Feb 16, 2027).')
            },
            {
                'week': '4-5 (Feb 2–11)',
                'title': 'Computer Vision and 3D Reconstruction',
                'topics': [
                    'Image formation, camera calibration and transformations between camera, body and world frames',
                    'Feature detection and matching',
                    'Epipolar geometry and stereo vision',
                    'Structure from Motion (SfM)',
                    'Multi-View Stereo (MVS)',
                    'Visual odometry and visual SLAM, introduced in week 5 in preparation for A3'
                ],
                'assignment': ('A3: Check frames and calibration, then run ORB-SLAM3 in ROS 2 on a recorded or '
                               'fixed drone trajectory from the Bishop Fault Scarp PX4 simulation. Measure pose '
                               'error against simulator truth (due Feb 23, 2027).')
            },
            {
                'week': '6 (Feb 16–18)',
                'title': 'Scene Representation, View Synthesis, and Scene Analysis',
                'topics': [
                    'Scene representation: Orthomaps, pointcloud, mesh models, voxel grids, implicit surface models, and surfels',
                    'View synthesis: Neural Radiance Fields (NeRF), and Gaussian Splatting',
                    'Scene analysis: Semantic segmentation of images and point clouds leveraging neural networks'
                ],
                'assignment': ('A4: Reconstruct an Apollo 17 or lunar analogue scene. Use a held-out view to '
                               'identify where the reconstruction is uncertain and explain what the input views missed.')
            },
            {
                'week': '7 (Feb 23–25)',
                'title': 'Sampling Strategies and Information Theory',
                'topics': [
                    'Information theory fundamentals',
                    'Active sampling and exploration',
                    'Multi-armed bandits and Bayesian optimization',
                    'Information gain in exploration'
                ],
                'assignment': ('A5 (required AI comparison): On JWST data or a map, compare a fixed sampling plan '
                               'with an adaptive policy, such as a Gaussian process that chooses the most '
                               'uncertain location next. Use equal budgets and compare prediction error on the same held-out '
                               'observations. No deep Q-network is required.')
            },
            {
                'week': '8-9 (Mar 2–4 and Mar 16–18)',
                'title': 'Digital Twins, World Models and Mission Operations',
                'topics': [
                    'The DeepGIS and OpenUAV ecosystem: browser-run Gazebo and PX4 twins, and a geospatial '
                    'mission operations system for field science and exploration',
                    'Worlds: building a twin from real data (terrain models, orthomosaics, assets, light and '
                    'gravity) and what each simplification costs at the lunar south pole, in lunar orbit and '
                    'at Earth field sites',
                    'Scene graphs: objects, places and their relations, fused from several detectors under one taxonomy',
                    'World models: beliefs about what exists, and since when, kept as evidence in a factor graph; '
                    'contrast with learned video world models',
                    'Exploration with mission operations tools: plain-language requests become typed, checked '
                    'actions, a person confirms every command, and vehicle readings are registered back into the world model',
                    'Case study - earthquake geology: Virtual Shake Robot and ShakeBot, closing the loop on model '
                    'improvement with cyber-physical twins'
                ],
                'assignment': ('Midterm checkpoint: Plan a baseline survey in DeepGIS, fly it in an OpenUAV twin, '
                               'and compare the vehicle’s observations with your map prediction. Keep the route, '
                               'budget and result for the challenge. The suggested project list is handed out here.')
            },
            {
                'week': '10-11 (Mar 23–Apr 1)',
                'title': 'Active Perception and SLAM',
                'topics': [
                    'Week 10: active view selection, exploration-exploitation trade-offs, resource-constrained planning',
                    'Week 11: information-theoretic SLAM, uncertainty-aware mapping'
                ],
                'assignment': ('Midterm challenge (target Mar 25, 2027): Now let the vehicle choose its next view. '
                               'Compare the result with the checkpoint’s fixed-route baseline under the same budget. '
                               'Final project proposal: target Apr 1, 2027.')
            },
            {
                'week': '12-13 (Apr 6–15)',
                'title': 'Policy Learning and Multi-Vehicle Coordination',
                'topics': [
                    'Week 12: behavior cloning, policy search and reinforcement learning basics, domain randomization, sim-to-real transfer',
                    'Week 13: distributed bandits, multi-agent exploration, collaborative information gathering, '
                    'decentralized decisions, communication-aware sampling'
                ],
                'assignment': ('A6: Train a small neural-network policy to imitate your A2 LQR controller, with domain '
                               'randomization, and compare the two on the held-out disturbance from A2 (target Apr 15, 2027). '
                               'In class: compare what two vehicles learn with and without a shared map. Use the result '
                               'to discuss when sharing an observation is worth the communication cost.')
            },
            {
                'week': '14-15 (Apr 20–29)',
                'title': 'Extreme Environment Operations',
                'topics': [
                    'Risk-aware exploration',
                    'Robust sampling strategies',
                    'Adaptive resource allocation',
                    'Environmental uncertainty modeling',
                    'Safety-constrained learning'
                ],
                'assignment': ('Final group project: Demonstrate one tested change to your system. Show the '
                               'baseline beside the changed run and explain any failure or trade-off.')
            }
        ],
        'grading': {
            'Assignments': {
                'percentage': 20,
                'description': 'Six individual assignments, A1 through A6, weighted equally.'
            },
            'Midterm Project': {
                'percentage': 20,
                'description': ('The weeks 8–9 plan/fly/compare checkpoint and the information-driven '
                                'autonomy challenge are one project. Use the checkpoint as the baseline for '
                                'your comparison in a digital twin or on a physical vehicle. '
                                'Each student submits their own report and takes an individual viva voce.')
            },
            'Final Project': {
                'percentage': 50,
                'description': ('As a group, implement and document one change to an end-to-end autonomous '
                                'system. Compare it with a baseline using the same test. Continue the midterm '
                                'or choose another space exploration, planetary science or Earth observation topic. '
                                'Of the 50%, project execution counts 20%, the individual report 15%, the individual '
                                'viva voce 10% and the presentation 5%.')
            },
            'Class Participation': {
                'percentage': 10,
                'description': ('Weekly thought experiments and short quizzes. Predict what will happen in a '
                                'space exploration thought experiment. Use a flight log, image or measurement '
                                'to revise your prediction or explain why it held.')
            }
        },
        'tutorials': {
            'Computer Vision': [
                {
                    'title': 'Multi-View Geometry',
                    'description': 'Epipolar geometry, fundamental matrix, and camera calibration',
                    'difficulty': 'Intermediate',
                    'url': 'multiview_geometry'
                },
                {
                    'title': 'Bundle Adjustment',
                    'description': 'Interactive demo of bundle adjustment with multiple cameras',
                    'difficulty': 'Advanced',
                    'url': 'bundle_adjustment_buddy'
                },
            ],
            'Control and Planning': [
                {
                    'title': 'Drone Control Primer',
                    'description': 'Interactive introduction to drone control and navigation',
                    'difficulty': 'Advanced',
                    'url': 'drone_buddy'
                },
                {
                    'title': 'Path Planning',
                    'description': 'A*, RRT, and potential fields algorithms',
                    'difficulty': 'Intermediate',
                    'url': 'path_planning_buddy'
                },
                {
                    'title': 'Cart Pole Control',
                    'description': 'LQR control for inverted pendulum',
                    'difficulty': 'Advanced',
                    'url': 'cart_pole_lqr_buddy'
                }
            ],
            'Estimation': [
                {
                    'title': 'Parameter Estimation',
                    'description': 'Least-squares estimation for linear regression',
                    'difficulty': 'Intermediate',
                    'url': 'param_estimation_buddy'
                },
                {
                    'title': 'Random Sample Consensus (RANSAC)',
                    'description': 'Hands-on implementation of RANSAC for robust model fitting with outlier rejection',
                    'difficulty': 'Beginner',
                    'url': 'ransac_buddy'
                },
                {
                    'title': 'Gaussian Processes',
                    'description': 'Interactive visualization of GP regression for spatial prediction and uncertainty estimation',
                    'difficulty': 'Advanced',
                    'url': 'gaussian_processes_buddy'
                },
                {
                    'title': 'Information-based Sampling',
                    'description': 'Cross-Entropy Sampling',
                    'difficulty': 'Intermediate',
                    'url': 'sampling_buddy'
                },
                {
                    'title': 'Sensor Fusion',
                    'description': 'Interactive Kalman filter demo showing process vs measurement noise trade-offs in fast-moving systems',
                    'difficulty': 'Advanced',
                    'url': 'sensor_fusion_buddy'
                }
            ],
            'Optimization and Learning': [
                {
                    'title': 'Multi-Armed Bandit Tutorial',
                    'description': 'Interactive demonstration of exploration vs. exploitation in Multi-Armed Bandit problems, comparing human performance against common algorithms like ε-Greedy, UCB1, and Thompson Sampling.',
                    'difficulty': 'Intermediate',
                    'url': 'multi_armed_bandit_buddy'
                }
            ],
        },
        'recommended_books': [
            {
                'title': 'Optimal State Estimation: Kalman, H Infinity, and Nonlinear Approaches',
                'authors': 'Dan Simon',
                'description': 'A comprehensive guide to state estimation techniques with practical applications in navigation and control systems.'
            },
            {
                'title': 'Pattern Recognition and Machine Learning',
                'authors': 'Christopher M. Bishop',
                'description': 'The definitive text on modern pattern recognition methods with a focus on Bayesian techniques and machine learning algorithms.',
                'url': 'https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf'
            },
            {
                'title': 'Multiple View Geometry in Computer Vision',
                'authors': 'Richard Hartley and Andrew Zisserman',
                'description': 'The foundational text for understanding geometric relationships between multiple views and 3D reconstruction techniques.'
            },
            {
                'title': 'Optimal Control and Estimation',
                'authors': 'Robert F. Stengel',
                'description': 'A classic text bridging theory and practice in optimal control, estimation, and stochastic systems analysis.'
            }
        ]
    }
    add_interstellar(data['modules'])
    data['interstellar_intro'] = INTRO
    add_worlds(data['modules'])
    data['worlds'] = WORLDS
    data['lab_reports'] = LAB_REPORTS
    data['lab_twins'] = LAB_TWINS
    data['worlds_intro'] = WORLDS_INTRO
    data['worlds_later'] = WORLDS_LATER
    data['projects'] = SUGGESTED_PROJECTS
    data['ways_to_take'] = WAYS_TO_TAKE
    data['outcomes_intro'] = OUTCOMES_INTRO
    data['outcomes'] = OUTCOMES
    data['outcomes_careers'] = OUTCOMES_CAREERS
    return data

def ses598_course_view(request):
    """View function for the SES598 course page"""
    return render(request, 'ses598_course.html', {'syllabus': get_ses598_course_data()})

def ses598_syllabus_pdf(request):
    """Serve the syllabus from the repo, so publishing it needs no collectstatic or nginx change."""
    path = settings.BASE_DIR / 'course' / 'ses598-2027' / 'SES598_Syllabus_Spring2027.pdf'
    return FileResponse(open(path, 'rb'), content_type='application/pdf', filename=path.name)

def dreamslab_home_view(request):
    """DREAMS Lab home page"""
    course_data = get_ses598_course_data()
    context = {
        'research_areas': Research.objects.all(),
        'people': People.objects.filter(status=People.CURRENT).select_related('role').order_by(
            'role__display_order', '-graduation_year', 'last_name'),
        'alumni': People.objects.filter(status=People.ALUMNI).select_related('role').order_by('last_name', 'first_name'),
        'publications': Publication.objects.all(),
        'funding_source': FundingSource.objects.all(),
        'assets': Asset.objects.all(),
        'course': course_data['course_info']
    }
    return render(request, 'home.html', context)

# Update the OpenUAV URL to use the consolidated view
def openuav_home_view(request):
    """OpenUAV home page using the consolidated interface"""
    return redirect('openuav_manager:container_list')

from django.views.decorators.csrf import csrf_exempt

@csrf_exempt
@require_http_methods(["GET", "OPTIONS"])
def get_available_layers(request):
    """Return available map layers organized by category"""
    if request.method == "OPTIONS":
        response = JsonResponse({})
        response["Access-Control-Allow-Origin"] = "*"
        response["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response["Access-Control-Allow-Headers"] = "Content-Type"
        return response
        
    try:
        logger.info("Fetching available layers...")
        
        # Define empty layer groups
        layers = {
            "tiles_media": {
                "name": "Media Tiles",
                "layers": []
            },
            "tileserver": {
                "name": "Base Layers",
                "layers": []
            }
        }
        
        # Log the final layer configuration
        logger.info(f"Returning layers configuration: {json.dumps(layers, indent=2)}")
        
        response = JsonResponse(layers)
        response["Access-Control-Allow-Origin"] = "*"
        return response
    except Exception as e:
        logger.error(f"Error in get_available_layers: {e}", exc_info=True)
        response = JsonResponse({"error": str(e)}, status=500)
        response["Access-Control-Allow-Origin"] = "*"
        return response

@csrf_exempt
@require_http_methods(["GET", "OPTIONS"])
def get_category_info(request):
    """Return category information for map layers"""
    logger.info(f"Received {request.method} request for get_category_info")
    logger.info(f"Request headers: {dict(request.headers)}")
    
    if request.method == "OPTIONS":
        logger.info("Handling OPTIONS request")
        response = JsonResponse({})
        response["Access-Control-Allow-Origin"] = "*"
        response["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response["Access-Control-Allow-Headers"] = "Content-Type"
        logger.info(f"OPTIONS response headers: {dict(response.headers)}")
        return response
        
    try:
        logger.info("Fetching category information...")
        
        # Define the categories in the format expected by the frontend
        categories = {
            'Rock': { 
                'color': '#FF0000', 
                'id': 1,
                'description': 'Rock features and formations'
            },
            'Vegetation': { 
                'color': '#00FF00', 
                'id': 2,
                'description': 'Vegetation and plant life'
            },
            'Shadow': { 
                'color': '#0000FF', 
                'id': 3,
                'description': 'Shadow areas and dark regions'
            }
        }
        
        logger.info(f"Returning category information: {json.dumps(categories, indent=2)}")
        
        response = JsonResponse(categories)
        response["Access-Control-Allow-Origin"] = "*"
        response["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response["Access-Control-Allow-Headers"] = "Content-Type"
        logger.info(f"GET response headers: {dict(response.headers)}")
        return response
    except Exception as e:
        logger.error(f"Error in get_category_info: {e}", exc_info=True)
        response = JsonResponse({"error": str(e)}, status=500)
        response["Access-Control-Allow-Origin"] = "*"
        response["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response["Access-Control-Allow-Headers"] = "Content-Type"
        return response

def drone_buddy_view(request):
    """View function for the drone buddy challenge"""
    return render(request, 'widgets/drone_buddy.html')

@csrf_exempt
@require_http_methods(["POST"])
def save_drone_code(request):
    """Save the drone controller code"""
    try:
        data = json.loads(request.body)
        code = data.get('code')
        if not code:
            return JsonResponse({'error': 'No code provided'}, status=400)
            
        # Save the code to a file in the user's session directory
        session_id = request.session.get('openuav_session_id')
        if not session_id:
            session_id = str(uuid.uuid4())
            request.session['openuav_session_id'] = session_id
            
        code_dir = os.path.join(settings.MEDIA_ROOT, 'drone_code', session_id)
        os.makedirs(code_dir, exist_ok=True)
        
        with open(os.path.join(code_dir, 'drone_controller.py'), 'w') as f:
            f.write(code)
            
        return JsonResponse({'status': 'success'})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@csrf_exempt
@require_http_methods(["POST"])
def run_drone_tests(request):
    """Run tests on the drone controller code"""
    try:
        session_id = request.session.get('openuav_session_id')
        if not session_id:
            return JsonResponse({'error': 'No session found'}, status=400)
            
        code_path = os.path.join(settings.MEDIA_ROOT, 'drone_code', session_id, 'drone_controller.py')
        if not os.path.exists(code_path):
            return JsonResponse({'error': 'No code found'}, status=404)
            
        # Run the tests (mock implementation for now)
        test_results = {
            'status': 'success',
            'tests': [
                {'name': 'test_initialization', 'passed': True, 'message': 'Controller initialized correctly'},
                {'name': 'test_hover', 'passed': True, 'message': 'Hover control implemented correctly'},
                {'name': 'test_movement', 'passed': True, 'message': 'Movement control implemented correctly'}
            ]
        }
        return JsonResponse(test_results)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def cart_pole_lqr_buddy_view(request):
    """View function for the cart pole LQR tutorial"""
    return render(request, 'widgets/cart_pole_lqr_buddy.html')

def sampling_buddy_view(request):
    return render(request, 'widgets/sampling_buddy.html')

def gp_ucb_buddy_view(request):
    return render(request, 'widgets/gp_ucb_buddy.html')

def bundle_adjustment_buddy_view(request):
    """View function for the bundle adjustment tutorial page."""
    return render(request, 'widgets/bundle_adjustment_buddy.html')

def tutorials_home(request):
    """Render the tutorials home page"""
    return render(request, 'ses598_tutorials.html')

def stereo_buddy(request):
    """Render the stereo vision tutorial"""
    context = {
        'title': 'Stereo Vision for Planetary Mapping',
        'difficulty': 'beginner',
        'tutorial_id': 'stereo_vision'
    }
    return render(request, 'widgets/stereo_buddy.html', context)

def slam_buddy(request):
    """Render the SLAM tutorial"""
    context = {
        'title': 'SLAM Implementation',
        'difficulty': 'intermediate',
        'tutorial_id': 'slam'
    }
    return render(request, 'widgets/slam_buddy.html', context)

def sensor_fusion_buddy(request):
    """Render the sensor fusion tutorial"""
    context = {
        'title': 'Multi-Sensor Fusion',
        'difficulty': 'intermediate',
        'tutorial_id': 'sensor_fusion'
    }
    return render(request, 'widgets/sensor_fusion_buddy.html', context)

def multiview_geometry(request):
    """Render the multi-view geometry tutorial"""
    context = {
        'title': 'Multi-View Reconstruction',
        'difficulty': 'advanced',
        'tutorial_id': 'multiview'
    }
    return render(request, 'widgets/multiview_geometry.html', context)

from django.db.models import Avg, Max
from django.contrib.admin.views.decorators import staff_member_required

@staff_member_required
def quiz_admin_view(request):
    """Report stored scores and latest responses, keeping quiz editions separate."""
    from itertools import groupby

    banks = {quiz_id: readiness.PARTS[part] for part, quiz_id in READINESS_IDS.items()}
    all_quiz_ids = QuizSubmission.objects.values_list('quiz_id', flat=True).distinct().order_by('quiz_id')
    selected_quiz_id = request.GET.get('quiz_id')
    submissions = QuizSubmission.objects.order_by('quiz_id', '-submission_date', '-pk')
    if selected_quiz_id:
        submissions = submissions.filter(quiz_id=selected_quiz_id)

    groups = {}
    quiz_statistics = {}
    chart_data = []
    for quiz_id, rows in groupby(submissions.iterator(), key=lambda row: row.quiz_id):
        bank = banks.get(quiz_id)
        retro_p2 = quiz_id == 'SES598_2025_RETRO_P2'
        if bank:
            questions = {q['id']: {'topic': q['topic'], 'correct_answer': q['correct']} for q in bank}
        else:
            questions = {f'q{i}': {} for i in range(1, 11 if retro_p2 else 16)}
            if retro_p2 or quiz_id == 'SES598_2025_RETRO_P1':
                retro_key = json.loads(get_correct_answers())
                for i, (key, stats) in enumerate(questions.items(), start=16):
                    stats['correct_answer'] = retro_key[f'q{i}' if retro_p2 else key]
        for stats in questions.values():
            stats.update(total_answers=0, answer_distribution={})
            if 'correct_answer' in stats:
                stats['correct_answers'] = 0

        seen = set()
        histogram = [0] * 10
        total_score = 0
        for row in rows:
            anonymous = bool(bank) and row.email in ('Anonymous', '', None)
            if anonymous:
                # This ID links parts/retries of an attempt, not people. Keep it
                # server-side. If missing, there is no basis to link two rows.
                group = ('attempt', row.session_id) if row.session_id else ('row', row.pk)
            else:
                group = ('email', row.email)
            result = groups.setdefault(group, {
                'email': '' if anonymous else row.email,
                'is_anonymous_attempt': anonymous,
                'quiz_attempts': [],
            })
            latest = group not in seen
            if latest:
                seen.add(group)
                total_score += row.total_score
                histogram[min(int(max(0, min(100, row.total_score)) // 10), 9)] += 1

            answers = {}
            for i, (key, stats) in enumerate(questions.items(), start=16):
                answer = getattr(row, key)
                detail = {'answer': answer}
                if 'correct_answer' in stats and answer:
                    detail['is_correct'] = answer == stats['correct_answer']
                answers[f'q{i}' if retro_p2 else key] = detail
                if latest and answer:
                    stats['total_answers'] += 1
                    counts = stats['answer_distribution']
                    counts[answer] = counts.get(answer, 0) + 1
                    if detail.get('is_correct'):
                        stats['correct_answers'] += 1
            result['quiz_attempts'].append({
                'quiz_id': quiz_id, 'score': row.total_score,
                'submission_date': row.submission_date, 'questions': answers, 'is_latest': latest,
            })

        rates = []
        for stats in questions.values():
            if 'correct_answer' in stats:
                count = stats['total_answers']
                stats['correct_percentage'] = stats['correct_answers'] * 100 / count if count else None
                rates.append(stats['correct_percentage'])
        quiz_statistics[quiz_id] = {
            'submissions_count': len(seen), 'average_score': total_score / len(seen),
            'questions_stats': questions, 'is_scored': bool(rates), 'is_readiness': bool(bank),
        }
        chart_data.append({'quiz_id': quiz_id, 'histogram': histogram, 'rates': rates})

    context = {
        'all_quiz_ids': all_quiz_ids,
        'selected_quiz_id': selected_quiz_id,
        'quiz_statistics': quiz_statistics,
        'chart_data': chart_data,
        'results': sorted(groups.values(), key=lambda result: result['email']),
    }
    return render(request, 'quiz_admin.html', context)

def ses598_course(request):
    # ... other code ...
    
    papers = [
        {
            'title': 'Assessment of the Mars 2020 Entry, Descent, and Landing Simulation',
            'url': 'https://ntrs.nasa.gov/api/citations/20210024480/downloads/Mars2020_Flight_Mechanics_Simulation_Paper_v3.pdf',
            'authors': 'P. D. Burkhart et al.',
            'year': '2021',
            'description': 'Comprehensive analysis of Mars 2020 EDL simulation and actual performance'
        },
        # ... other papers ...
    ]

    # ... rest of the function ...

def multi_armed_bandit_buddy_view(request):
    """Render the Multi-Armed Bandit visualization interface."""
    return render(request, 'widgets/multi_armed_bandit_buddy.html')


# ============================================================================
# SEMI-SUPERVISED LABELING VIEWS
# Following the pattern from deepgis/label
# ============================================================================

def semi_supervised_label_view(request):
    """
    Main view for semi-supervised labeling interface.
    Uses Mask2Former and Segment Anything for assisted labeling.
    """
    return render(request, 'semi_supervised_label.html', {
        'page_title': 'Semi-Supervised Labeling Tool',
        'model_types': ['mask2former', 'segment_anything'],
    })


@csrf_exempt
def generate_assisted_labels(request):
    """
    API endpoint to generate labels using segmentation model.
    
    POST data:
    - image_id: ID of image to label
    - model_type: 'mask2former' or 'segment_anything'
    - confidence_threshold: minimum confidence for predictions
    
    Returns:
    - GeoJSON with predicted labels
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        data = json.loads(request.body)
        image_id = data.get('image_id')
        model_type = data.get('model_type', 'mask2former')
        confidence_threshold = float(data.get('confidence_threshold', 0.5))
        
        if not image_id:
            return JsonResponse({'error': 'image_id required'}, status=400)
        
        # Import the segmentation script functions
        import sys
        from pathlib import Path
        scripts_dir = Path(settings.BASE_DIR) / 'dreams_laboratory' / 'scripts'
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        
        from segmentation_assisted_labeling import (
            load_segmentation_model, 
            predict_segmentation,
            mask_to_geojson
        )
        
        # Get image from deepgis-xr database if available
        try:
            deepgis_path = Path(settings.BASE_DIR) / 'deepgis-xr'
            if deepgis_path.exists():
                sys.path.insert(0, str(deepgis_path))
                os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'deepgis_xr.settings')
                import django
                django.setup()
                from deepgis_xr.apps.core.models import Image, CategoryType
                
                image = Image.objects.get(id=image_id)
                image_path = Path(image.path)
                
                # Get categories
                categories = ['background'] + [cat.name for cat in CategoryType.objects.all().order_by('id')]
                
                # Load model (you'll need to configure model path)
                model_path = Path(settings.BASE_DIR) / 'dreams_laboratory' / 'scripts' / 'multispectral_segmentation_model.pth'
                config_path = Path(settings.BASE_DIR) / 'dreams_laboratory' / 'scripts' / 'multispectral_vit.pth'
                
                if not model_path.exists():
                    return JsonResponse({
                        'error': 'Model not found. Please train a model first.',
                        'model_path': str(model_path)
                    }, status=404)
                
                # Load configuration
                import torch
                checkpoint = torch.load(config_path, map_location='cpu')
                config = checkpoint.get('config', checkpoint)
                config['num_classes'] = len(categories)
                
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                model = load_segmentation_model(model_path, config, device)
                
                # Predict
                mask = predict_segmentation(model, image_path, device, config['img_size'])
                
                # Convert to GeoJSON
                geojson = mask_to_geojson(
                    mask, 
                    categories,
                    (image.height, image.width),
                    confidence_threshold
                )
                
                return JsonResponse({
                    'success': True,
                    'geojson': geojson,
                    'image_id': image_id,
                    'num_predictions': len(geojson['features'])
                })
                
        except ImportError as e:
            return JsonResponse({
                'error': f'DeepGIS not available: {str(e)}',
                'suggestion': 'Make sure deepgis-xr submodule is initialized'
            }, status=500)
        except Exception as e:
            return JsonResponse({
                'error': f'Error generating labels: {str(e)}',
                'type': type(e).__name__
            }, status=500)
            
    except Exception as e:
        logger.error(f"Error in generate_assisted_labels: {e}")
        return JsonResponse({
            'error': str(e),
            'type': type(e).__name__
        }, status=500)


@csrf_exempt
def save_assisted_labels(request):
    """
    API endpoint to save refined labels.
    
    POST data:
    - image_id: ID of image
    - labels: GeoJSON with refined labels
    - user_id: ID of user (labeler)
    
    Returns:
    - success status
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        data = json.loads(request.body)
        image_id = data.get('image_id')
        labels_geojson = data.get('labels')
        user_id = data.get('user_id', 'anonymous')
        
        if not image_id or not labels_geojson:
            return JsonResponse({'error': 'image_id and labels required'}, status=400)
        
        # Save to deepgis-xr database
        try:
            import sys
            from pathlib import Path
            deepgis_path = Path(settings.BASE_DIR) / 'deepgis-xr'
            if deepgis_path.exists():
                sys.path.insert(0, str(deepgis_path))
                os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'deepgis_xr.settings')
                import django
                django.setup()
                from deepgis_xr.apps.core.models import Image, ImageLabel, CategoryType, Labeler
                
                image = Image.objects.get(id=image_id)
                
                # Get or create labeler
                labeler, _ = Labeler.objects.get_or_create(
                    name=user_id,
                    defaults={'email': f'{user_id}@assisted-labeling.local'}
                )
                
                # Save each label
                saved_count = 0
                for feature in labels_geojson.get('features', []):
                    category_name = feature['properties'].get('category')
                    geometry = feature['geometry']
                    
                    try:
                        category = CategoryType.objects.get(name=category_name)
                        
                        # Create ImageLabel
                        ImageLabel.objects.create(
                            image=image,
                            category=category,
                            labeler=labeler,
                            geometry=json.dumps(geometry),
                            confidence=feature['properties'].get('confidence', 1.0),
                            auto_generated=feature['properties'].get('auto_generated', False)
                        )
                        saved_count += 1
                    except CategoryType.DoesNotExist:
                        logger.warning(f"Category {category_name} not found")
                        continue
                
                return JsonResponse({
                    'success': True,
                    'saved_count': saved_count,
                    'image_id': image_id
                })
                
        except ImportError as e:
            return JsonResponse({
                'error': f'DeepGIS not available: {str(e)}'
            }, status=500)
            
    except Exception as e:
        logger.error(f"Error in save_assisted_labels: {e}")
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
def get_label_images(request):
    """
    API endpoint to get list of images for labeling.
    
    Query params:
    - limit: max number of images to return
    - offset: pagination offset
    - unlabeled_only: if true, return only unlabeled images
    
    Returns:
    - list of images with metadata
    """
    try:
        limit = int(request.GET.get('limit', 50))
        offset = int(request.GET.get('offset', 0))
        unlabeled_only = request.GET.get('unlabeled_only', 'false').lower() == 'true'
        
        # Get images from deepgis-xr database
        try:
            import sys
            from pathlib import Path
            deepgis_path = Path(settings.BASE_DIR) / 'deepgis-xr'
            if deepgis_path.exists():
                sys.path.insert(0, str(deepgis_path))
                os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'deepgis_xr.settings')
                import django
                django.setup()
                from deepgis_xr.apps.core.models import Image, ImageLabel
                
                queryset = Image.objects.all()
                
                if unlabeled_only:
                    # Filter to images with no labels
                    queryset = queryset.filter(imagelabel__isnull=True).distinct()
                
                total_count = queryset.count()
                images = queryset[offset:offset+limit]
                
                image_list = []
                for img in images:
                    label_count = ImageLabel.objects.filter(image=img).count()
                    image_list.append({
                        'id': img.id,
                        'name': img.name,
                        'path': img.path,
                        'url': img.url if hasattr(img, 'url') else None,
                        'width': img.width,
                        'height': img.height,
                        'label_count': label_count,
                        'created_at': img.created_at.isoformat() if hasattr(img, 'created_at') else None
                    })
                
                return JsonResponse({
                    'success': True,
                    'images': image_list,
                    'total': total_count,
                    'offset': offset,
                    'limit': limit
                })
                
        except ImportError as e:
            return JsonResponse({
                'error': f'DeepGIS not available: {str(e)}'
            }, status=500)
            
    except Exception as e:
        logger.error(f"Error in get_label_images: {e}")
        return JsonResponse({'error': str(e)}, status=500)


# ==============================================================================
# Earth Innovation Hub Views
# ==============================================================================

def earthinnovationhub_home(request):
    """Earth Innovation Hub home page"""
    return render(request, 'earthinnovationhub/home.html')

def earthinnovationhub_journal(request):
    """Earth Innovation Hub journal/blog listing"""
    return render(request, 'earthinnovationhub/journal.html')

def earthinnovationhub_article_mcp(request):
    """Article: From Meshes to Meaning - MCP Digital Twin Synthesis"""
    return render(request, 'earthinnovationhub/article_mcp.html')

def earthinnovationhub_article_welcome(request):
    """Article: Welcome to Earth Innovation Hub"""
    return render(request, 'earthinnovationhub/article_welcome.html')

def earthinnovationhub_navagunjara(request):
    """Navagunjara Reborn project page"""
    return render(request, 'earthinnovationhub/navagunjara.html')