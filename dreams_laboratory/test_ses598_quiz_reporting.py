"""Staff dashboard regressions; all rows are synthetic, in Django's test DB."""
import json
import re
import shutil
import subprocess
from unittest import skipUnless

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .models import QuizSubmission


class QuizReportingTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.staff = get_user_model().objects.create_user(username='reporter', is_staff=True)
        # Deliberately use stored percentages that cannot be reconstructed
        # from q1. A report must not recalculate grades from any answer bank.
        fixtures = (
            ('S27RDY1', 'Anonymous', 'a', 18, '0'),
            ('S27RDY1', 'Anonymous', 'a', 81, '2'),
            ('S27RDY1', 'Anonymous', 'b', 39, '0'),
            ('S27RDY1', 'named@example.org', 'c', 10, '0'),
            ('S27RDY1', 'named@example.org', 'd', 60, '2'),
            ('S27RDY2', 'Anonymous', 'a', 100, '3'),
            ('SES598', 'Anonymous', 'e', 17, 'A'),
            ('SES598', 'Anonymous', 'f', 23, 'B'),
            ('SES598_2025_RETRO_P1', 'named@example.org', 'g', 30, 'B'),
            ('SES598_2025_RETRO_P2', 'named@example.org', 'h', 50, 'B'),
        )
        for quiz_id, email, group, score, q1 in fixtures:
            QuizSubmission.objects.create(quiz_id=quiz_id, email=email, session_id='opaque-test-' + group,
                                          total_score=score, q1=q1)

    def report(self, **filters):
        self.client.force_login(self.staff)
        response = self.client.get(reverse('quiz_admin'), filters)
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, 'opaque-test-')
        return response

    def test_staff_access_required(self):
        url = reverse('quiz_admin')
        self.assertEqual(self.client.get(url).status_code, 302)
        self.client.force_login(get_user_model().objects.create_user(username='nonstaff'))
        self.assertEqual(self.client.get(url).status_code, 302)

    def test_latest_scores_and_topic_counts_stay_with_their_edition(self):
        response = self.report()
        stats = response.context['quiz_statistics']
        one = stats['S27RDY1']
        self.assertEqual((one['submissions_count'], one['average_score']), (3, 60))
        question = one['questions_stats']['q1']
        self.assertEqual(len(one['questions_stats']), 5)
        self.assertContains(response, question['topic'])
        self.assertEqual(question['answer_distribution'], {'2': 2, '0': 1})
        self.assertEqual(question['correct_answers'], 2)
        self.assertAlmostEqual(question['correct_percentage'], 200 / 3)
        self.assertEqual(stats['S27RDY2']['questions_stats']['q1']['correct_percentage'], 100)
        self.assertEqual(stats['SES598']['average_score'], 23)
        self.assertEqual(stats['SES598']['submissions_count'], 1)  # legacy email grouping
        self.assertFalse(stats['SES598']['is_scored'])
        self.assertEqual(stats['SES598_2025_RETRO_P2']['questions_stats']['q1']['correct_answer'], 'B')
        self.assertContains(response, 'Anonymous attempt group', count=2)
        groups = [r for r in response.context['results'] if r['is_anonymous_attempt']]
        self.assertEqual(sorted(len(r['quiz_attempts']) for r in groups), [1, 3])
        self.assertEqual(sum(a['is_latest'] for r in groups for a in r['quiz_attempts']), 3)
        payload = re.search(r'<script\b[^>]*id="quiz-chart-data"[^>]*>(.*?)</script>',
                            response.content.decode(), re.S)
        charts = {item['quiz_id']: item for item in json.loads(payload[1])}
        self.assertEqual(set(charts), set(stats))
        self.assertEqual(charts['S27RDY1']['histogram'], [0, 0, 0, 1, 0, 0, 1, 0, 1, 0])
        self.assertAlmostEqual(charts['S27RDY1']['rates'][0], 200 / 3)
        self.assertIsNone(charts['S27RDY1']['rates'][1])  # missing, not an incorrect answer

    def test_filter_and_anonymous_rows_without_group_keys(self):
        for group in ('', None):
            QuizSubmission.objects.create(quiz_id='S27RDY2', email='Anonymous', session_id=group,
                                          total_score=40, q1='0')
        response = self.report(quiz_id='S27RDY2')
        self.assertEqual(list(response.context['quiz_statistics']), ['S27RDY2'])
        self.assertEqual(response.context['quiz_statistics']['S27RDY2']['submissions_count'], 3)
        self.assertContains(response, 'Anonymous attempt group', count=3)
        self.assertNotContains(response, 'data-email="Anonymous"')

    @skipUnless(shutil.which('node'), 'node --check requires Node.js')
    def test_mixed_quiz_chart_script_parses(self):
        scripts = re.findall(r'<script>(.*?)</script>', self.report().content.decode(), re.S)
        chart_script, = [s for s in scripts if 'new Chart(' in s]
        result = subprocess.run(['node', '--check'], input=chart_script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
