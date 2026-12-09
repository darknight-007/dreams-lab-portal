r"""Public quiz HTTP, persistence, and certificate regressions.

Offline from the portal checkout (Django creates an in-memory SQLite test DB):

    docker run --rm --network none -v "$PWD:/app:ro" -w /tmp \
      -e SECRET_KEY=offline-tests-only -e PYTHONDONTWRITEBYTECODE=1 \
      --entrypoint python3 dreams-lab-portal_web:latest /app/manage.py test \
      dreams_laboratory.test_ses598_readiness dreams_laboratory.test_ses598_course
"""
from datetime import timedelta
from unittest.mock import patch

from django.contrib.sessions.backends.db import SessionStore
from django.db import DatabaseError
from django.test import Client, TestCase, override_settings
from django.test.html import parse_html
from django.urls import reverse
from django.utils import timezone
from reportlab import rl_config

from . import ses598_readiness as bank
from .models import QuizSubmission
from .test_ses598_course import element, text


# Solve the learner-facing options independently of the view's grading key.
SOLUTIONS = {1: "24132", 2: "32414"}


def page(response):
    return element(parse_html(response.content.decode()))


def hidden_fields(form):
    return {i.attrib["name"]: i.attrib["value"]
            for i in form.findall(".//input[@type='hidden']")}


@override_settings(SESSION_ENGINE="django.contrib.sessions.backends.db")
class ReadinessQuizTests(TestCase):
    def setUp(self):
        self.parts = {1: reverse("ses598_quiz"), 2: reverse("ses598_quiz_part2")}
        self.pdf = reverse("generate_certificate")
        self.reset = reverse("reset_quiz")

    def form(self, part, retry=False):
        response = self.client.get(self.parts[part], {"retry": "1"} if retry else {})
        self.assertEqual(response.status_code, 200)
        forms = [f for f in page(response).iter("form") if f.find(".//fieldset") is not None]
        self.assertEqual(len(forms), 1)
        return forms[0]

    def payload(self, part, correct=5, retry=False):
        data = hidden_fields(self.form(part, retry=retry))
        self.assertEqual(data["question_version"], bank.VERSION)
        self.assertTrue(data["attempt_revision"])
        data.update({f"q{i}": value if i <= correct else "0"
                     for i, value in enumerate(SOLUTIONS[part], start=1)})
        return data

    def submit(self, part, correct=5, retry=False, **extra):
        data = self.payload(part, correct, retry)
        response = self.client.post(self.parts[part], {**data, **extra}, follow=True)
        self.assertEqual(response.redirect_chain, [(self.parts[part], 302)])
        self.assertContains(response, f"{correct}/5 correct")
        return response

    def seed_session(self, **values):
        session = self.client.session
        session.update(values)
        session.save()

    def certificate(self, **post_fields):
        # Inspect actual one-page PDFs; disabling compression for these requests
        # leaves their text readable without an external program or PDF library.
        with patch.object(rl_config, "pageCompression", 0):
            response = self.client.post(self.pdf, post_fields)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertIn("attachment;", response["Content-Disposition"])
        self.assertTrue(response.content.startswith(b"%PDF-"))
        self.assertTrue(response.content.rstrip().endswith(b"%%EOF"))
        return response.content

    def test_quiz_is_accessible_without_login_or_answer_key(self):
        for part in (1, 2):
            with self.subTest(part=part):
                form = self.form(part)
                self.assertEqual(form.attrib["method"].lower(), "post")
                email = form.find(".//input[@name='email']")
                if part == 1:
                    self.assertIsNotNone(email)
                    self.assertNotIn("required", email.attrib)
                    self.assertIsNotNone(form.find(f".//label[@for='{email.attrib['id']}']"))
                else:
                    self.assertIsNone(email)
                fields = form.findall(".//fieldset")
                self.assertEqual(len(fields), 5)
                response = self.client.get(self.parts[part])
                body_text = text(page(response))
                for question, field in zip(bank.PARTS[part], fields):
                    self.assertIn(question["prompt"], text(field.find("legend")))
                    # Every option, including "not sure", has a visible label.
                    labels = field.findall(".//label")
                    choices = [label.find(".//input[@type='radio']") for label in labels]
                    self.assertTrue(all(c is not None for c in choices))
                    self.assertTrue(all(c.get("name") == question["id"] for c in choices))
                    self.assertCountEqual([(c.attrib["value"], text(label))
                                           for c, label in zip(choices, labels)],
                                          [*question["options"], ("0", "Not sure yet")])
                    self.assertFalse(any("checked" in c.attrib for c in choices))
                    self.assertNotIn(question["explanation"], body_text)
                self.assertNotContains(response, "Correct answer:")
                self.assertNotContains(response, 'data-correct')
                if part == 1:
                    self.submit(1)

    def test_anonymous_perfect_score_feedback_and_stable_certificate(self):
        self.submit(1)
        result = self.submit(2, email="not-the-participant@example.org")
        rendered = page(result)
        self.assertContains(result, "100%")
        self.assertIsNotNone(rendered.find(f".//form[@action='{self.pdf}']"))
        for question in bank.PARTS[2]:
            self.assertIn(question["explanation"], text(rendered))
            self.assertIsNotNone(rendered.find(f".//a[@href='{question['prep_url']}']"))

        one, two = QuizSubmission.objects.order_by("pk")
        self.assertNotEqual(one.quiz_id, two.quiz_id)
        self.assertTrue(one.session_id)
        self.assertEqual(one.session_id, two.session_id)
        self.assertNotEqual(one.session_id, self.client.session.session_key)
        for part, submission in enumerate((one, two), start=1):
            self.assertEqual(submission.total_score, 100)
            self.assertEqual(submission.email, "Anonymous")
            self.assertEqual("".join(getattr(submission, f"q{i}") for i in range(1, 6)),
                             SOLUTIONS[part])
        completed_at = self.client.session["quiz_part2_completed_at"]
        self.assertTrue(completed_at)
        self.assertContains(result, completed_at)
        first = self.certificate(email="forged@example.org")
        self.assertIn(b"Anonymous participant", first)
        self.assertNotIn(b"forged@example.org", first)
        later = timezone.now() + timedelta(hours=2)
        with patch.object(timezone, "now", return_value=later):
            second = self.certificate()
        for pdf in (first, second):
            self.assertIn(b"100%", pdf)
            self.assertIn(completed_at.encode(), pdf)
        # A second browser cannot obtain this certificate by supplying scores.
        stranger = Client().post(self.pdf, {"quiz_part1_score": 100, "quiz_part2_score": 100})
        self.assertEqual(stranger.status_code, 400)
        self.assertEqual(QuizSubmission.objects.count(), 2)

    def test_cutoffs_and_named_identity_survive_part_two(self):
        email = "learner@example.org"
        self.submit(1, correct=3, email=email)
        result = self.submit(2, correct=4, email="impostor@example.org")
        self.assertContains(result, "68%")
        self.assertContains(result, "Not sure yet")
        self.assertContains(result, "Correct answer:")
        self.assertEqual(self.client.session["quiz_email"], email)
        self.assertEqual(list(QuizSubmission.objects.order_by("pk").values_list(
            "email", "total_score", "q5")), [(email, 60, "0"), (email, 80, "0")])
        certificate = self.certificate()
        self.assertIn(email.encode(), certificate)
        self.assertIn(b"68%", certificate)

    def test_each_cutoff_is_required_regardless_of_weighted_score(self):
        self.submit(1, correct=2)
        for response in (self.client.get(self.parts[2]), self.client.post(self.parts[2])):
            self.assertRedirects(response, self.parts[1], fetch_redirect_response=False)
        self.assertEqual(self.client.post(self.pdf).status_code, 400)
        self.submit(1, retry=True)
        result = self.submit(2, correct=3, q5="2")  # One distractor and one "not sure".
        self.assertContains(result, "84%")
        self.assertIsNone(page(result).find(f".//form[@action='{self.pdf}']"))
        self.assertEqual(self.client.post(self.pdf).status_code, 400)

    def test_validation_preserves_answers_without_grading_or_writing(self):
        data = self.payload(1)
        missing = dict(data)
        del missing["q1"]
        for invalid in (missing, {**data, "q1": "9"}, {**data, "q1": ["1", "1"]},
                        {**data, "email": "not-an-email"}):
            with self.subTest(invalid=invalid.get("q1"), email=invalid.get("email")):
                response = self.client.post(self.parts[1], invalid)
                self.assertEqual(response.status_code, 400)
                rendered = page(response)
                self.assertIsNotNone(rendered.find(".//*[@role='alert']"))
                choice = rendered.find(f".//input[@name='q2'][@value='{data['q2']}']")
                self.assertIn("checked", choice.attrib)
                self.assertNotContains(response, "Correct answer:", status_code=400)
        self.assertNotIn("quiz_part1_completed", self.client.session)
        self.assertFalse(QuizSubmission.objects.exists())

    def test_old_question_form_does_not_grade_old_options_or_replace_results(self):
        self.submit(1)
        data = self.payload(1, retry=True)
        for version in (None, "prior-edition"):
            stale = dict(data)
            if version is None:
                del stale["question_version"]
            else:
                stale["question_version"] = version
            response = self.client.post(self.parts[1], stale)
            self.assertEqual(response.status_code, 400)
            rendered = page(response)
            self.assertFalse(any("checked" in i.attrib for i in rendered.iter("input")))
            self.assertEqual(hidden_fields(rendered)["question_version"], bank.VERSION)
        self.assertEqual(self.client.session["quiz_part1_score"], 100)
        self.assertEqual(QuizSubmission.objects.count(), 1)

    def test_duplicate_post_refresh_and_retry_across_tabs(self):
        data = self.payload(1)
        self.assertEqual(self.client.post(self.parts[1], data).status_code, 302)
        self.assertEqual(self.client.post(self.parts[1], data).status_code, 409)
        self.assertContains(self.client.get(self.parts[1]), "5/5 correct")
        self.assertEqual(QuizSubmission.objects.count(), 1)
        stale = self.payload(2)
        first_attempt = QuizSubmission.objects.get().session_id
        self.submit(2)
        # GET on a retry link has no side effects; submitting it replaces the
        # chosen part, and retrying Part 1 starts a different two-part attempt.
        self.form(1, retry=True)
        self.certificate()
        self.submit(2, correct=3, retry=True)
        self.assertEqual(self.client.post(self.pdf).status_code, 400)
        self.submit(1, retry=True)
        self.assertNotIn("quiz_part2_completed", self.client.session)
        self.assertNotEqual(QuizSubmission.objects.latest("pk").session_id, first_attempt)
        self.assertEqual(self.client.post(self.parts[2], stale).status_code, 409)
        self.assertEqual(QuizSubmission.objects.count(), 4)

    def test_reset_preserves_other_session_data_and_rejects_stale_forms(self):
        self.submit(1, email="former@example.org")
        self.submit(2)
        stale = self.payload(1, retry=True)
        self.seed_session(quiz_part2_q1_correct=True, unrelated="keep")
        self.assertEqual(self.client.get(self.reset).status_code, 405)
        self.certificate()
        self.assertRedirects(self.client.post(self.reset), self.parts[1])
        self.assertEqual(self.client.session["unrelated"], "keep")
        for key in ("quiz_email", "quiz_part1_completed", "quiz_part2_completed", "quiz_part2_q1_correct"):
            self.assertNotIn(key, self.client.session)
        self.assertEqual(self.client.post(self.pdf).status_code, 400)
        self.assertEqual(self.client.post(self.parts[1], stale).status_code, 409)
        del stale["attempt_revision"]
        self.assertIn(self.client.post(self.parts[1], stale).status_code, (400, 409))
        self.assertEqual(QuizSubmission.objects.count(), 2)

    def test_legacy_saved_scores_without_answer_flags_are_honored(self):
        # No new question/version/answer keys; no corresponding submission row.
        self.seed_session(quiz_part1_completed=True, quiz_part1_score=60.0,
                          quiz_part2_completed=True, quiz_part2_score=70.0)
        result = self.client.get(self.parts[2])
        self.assertContains(result, "64%")
        self.assertContains(result, "did not record a completion date")
        self.assertNotContains(result, "Correct answer:")
        certificate = self.certificate()
        for expected in (b"60%", b"70%", b"64%", b"Certificate issued:"):
            self.assertIn(expected, certificate)
        self.assertNotIn(b"Quiz completed:", certificate)
        self.assertFalse(QuizSubmission.objects.exists())

    def test_partial_legacy_session_can_finish_without_regrading_part_one(self):
        self.seed_session(quiz_part1_completed=True, quiz_part1_score=75,
                          quiz_email="legacy@example.org")
        self.assertEqual(self.client.post(self.pdf).status_code, 400)
        self.submit(2, correct=4)
        self.assertEqual(self.client.session["quiz_part1_score"], 75)
        self.assertEqual(QuizSubmission.objects.get().email, "legacy@example.org")
        certificate = self.certificate()
        self.assertIn(b"77%", certificate)
        self.assertIn(b"legacy@example.org", certificate)

    def test_csrf_required_for_grade_download_and_restart(self):
        self.client = Client(enforce_csrf_checks=True)
        for part in (1, 2):
            data = self.payload(part)
            token = data.pop("csrfmiddlewaretoken")
            self.assertEqual(self.client.post(self.parts[part], data).status_code, 403)
            self.assertEqual(self.client.post(self.parts[part], {
                **data, "csrfmiddlewaretoken": token}).status_code, 302)
        result = page(self.client.get(self.parts[2]))
        for url in (self.pdf, self.reset):
            self.assertEqual(self.client.post(url).status_code, 403)
            form = result.find(f".//form[@action='{url}']")
            self.assertIsNotNone(form)
            expected = 200 if url == self.pdf else 302
            self.assertEqual(self.client.post(url, hidden_fields(form)).status_code, expected)

    def test_failed_session_write_rolls_back_row_and_keeps_prior_certificate(self):
        self.submit(1, email="original@example.org")
        self.submit(2)
        original = dict(self.client.session)
        retry = self.payload(1, correct=0, retry=True)
        # Fail after the INSERT, not before. Reload the persisted session on
        # another request so an in-memory mutation cannot satisfy this check.
        with patch.object(SessionStore, "save", side_effect=DatabaseError("test only")):
            response = self.client.post(self.parts[1], retry)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(dict(self.client.session), original)
        self.assertEqual(QuizSubmission.objects.count(), 2)
        self.certificate()
        self.assertEqual(self.client.post(self.parts[1], retry).status_code, 302)
        self.assertEqual(self.client.session["quiz_part1_score"], 0)
        self.assertNotIn("quiz_part2_completed", self.client.session)
