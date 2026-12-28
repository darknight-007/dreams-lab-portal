"""Database-free regression tests for the public Spring 2027 syllabus."""
from xml.etree import ElementTree as ET

from django.contrib.auth import get_user_model
from django.test import RequestFactory, SimpleTestCase, override_settings
from django.test.html import parse_html
from django.urls import resolve, reverse


# The week of March 7 is break, not a teaching week.
MODULES = (
    ("State estimation and Controls", "1-3 (Jan 12–28)", (1, 2, 3)),
    ("Computer Vision and 3D Reconstruction", "4-5 (Feb 2–11)", (4, 5)),
    ("Scene Representation, View Synthesis, and Scene Analysis", "6 (Feb 16–18)", (6,)),
    ("Sampling Strategies and Information Theory", "7 (Feb 23–25)", (7,)),
    ("Digital Twins, World Models and Mission Operations", "8-9 (Mar 2–4 and Mar 16–18)", (8, 9)),
    ("Active Perception and SLAM", "10-11 (Mar 23–Apr 1)", (10, 11)),
    ("Policy Learning and Multi-Vehicle Coordination", "12-13 (Apr 6–15)", (12, 13)),
    ("Extreme Environment Operations", "14-15 (Apr 20–29)", (14, 15)),
)


def element(node):
    """Make Django's normalized test HTML tree searchable with stdlib XPath."""
    result = ET.Element(node.name, dict(node.attributes))
    for child in node.children:
        if not isinstance(child, str):
            result.append(element(child))
        elif len(result):
            result[-1].tail = child
        else:
            result.text = child
    return result


def text(node):
    return " ".join(" ".join(node.itertext()).split())


@override_settings(SESSION_ENGINE="django.contrib.sessions.backends.signed_cookies")
class Spring2027CourseTests(SimpleTestCase):
    def setUp(self):
        self.path = reverse("ses598_course")
        # Exercise the normal anonymous GET with session/auth middleware, but no DB.
        response = self.client.get(self.path)
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "ses598_course.html")
        self.page = element(parse_html(response.content.decode()))
        self.modules = response.context["syllabus"]["modules"]

    def test_published_course_facts_and_grading(self):
        self.assertEqual(self.path, "/dreamslab/ses598/")
        self.assertEqual(text(self.page.find(".//h1")), "SES 598: Autonomous Space Vehicles and AI")
        facts = self.page.findall(".//ul[@class='facts']/li")
        self.assertCountEqual([text(li) for li in facts], [
            "term Spring 2027", "class # 39591", "meets Tu/Th 10:30-11:45am",
            "where ISTB4 296, ASU Tempe campus", "instructor Dr. Jnaneshwar Das",
            "contact jdas5@asu.edu",
            "online section Live stream and recordings; section number to be announced",
        ])
        self.assertIsNotNone(self.page.find(f".//a[@href='{reverse('ses598_quiz')}']"))
        grades = self.page.findall(".//section[@id='grading']//li")
        self.assertCountEqual([text(li.find("h4")) for li in grades], [
            "Assignments 20%", "Midterm Project 20%", "Final Project 50%", "Class Participation 10%",
        ])
        midterm, = [li for li in grades if "Midterm" in text(li.find("h4"))]
        self.assertIn("one project", text(midterm))

    def test_online_section(self):
        section = self.page.find(".//section[@id='online']")
        self.assertIn("same rubric", text(section))
        rows = section.findall(".//tbody/tr")
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(len(row.findall("td")) == 3 for row in rows))
        self.assertIsNotNone(self.page.find(".//ul[@class='facts']//a[@href='#online']"))

    def test_syllabus_pdf_and_suggested_projects(self):
        path = reverse("ses598_syllabus_pdf")
        self.assertIsNotNone(self.page.find(f".//a[@href='{path}']"))
        response = self.client.get(path)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertTrue(b"".join(response.streaming_content).startswith(b"%PDF"))
        rows = self.page.findall(".//section[@id='deliverables']//tbody/tr")
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(len(row.findall("td")) == 5 for row in rows))

    def test_calendar_and_paired_thought_experiments(self):
        schedule = self.page.find(".//section[@id='schedule']")
        intro = text(schedule.find("./p"))
        self.assertIn("January 12 to April 29", intro)
        self.assertIn("March 7–14", intro)
        self.assertIn("between teaching weeks 8 and 9", intro)
        rows = schedule.findall(".//tbody/tr")
        self.assertEqual(len(rows), len(MODULES))
        prompts = []
        for row, (title, calendar, weeks) in zip(rows, MODULES):
            with self.subTest(module=title):
                self.assertEqual(text(row.find("td/span[@class='module']")), title)
                self.assertEqual(text(row.find("td/span[@class='week']")), f"week {calendar}")
                quiz_weeks = row.findall(".//details[@class='mcq']/ol/li/span")
                self.assertEqual({text(w) for w in quiz_weeks}, {f"week {w}" for w in weeks})
                thoughts = row.findall(".//div[@class='thought']")
                self.assertEqual([text(t.find("span")) for t in thoughts], [
                    "thought experiment · Cis-lunar orbit", "thought experiment · Moonbase",
                ])
                for thought in thoughts:
                    prompt = text(thought.find("p"))
                    self.assertTrue(prompt)
                    prompts.append(prompt)
        self.assertEqual(len(set(prompts)), 16)

    def test_deliverables_and_evidence_destinations(self):
        section, = self.page.findall(".//section[@id='deliverables']")
        self.assertIsNotNone(self.page.find(".//nav//a[@href='#deliverables']"))
        self.assertIsNotNone(self.page.find(".//section[@id='schedule']//a[@href='#deliverables']"))
        deliverables = section.findall("ol/li")
        labels = [text(li.find("b")) for li in deliverables]
        self.assertEqual(labels[:3], ["A1 · February 2:", "A2 · February 16:", "A3 · February 23:"])
        self.assertEqual(len(labels), 9)
        # Require the distinction, not a promise that a proposed date will hold.
        for label, name in zip(labels[3:], ("A4", "A5", "Midterm", "Final proposal", "A6", "Team final")):
            self.assertRegex(label, rf"^{name} · target \S")
        self.assertIn("not confirmed deadlines", text(section))
        self.assertIn("one midterm", text(deliverables[5]))
        self.assertEqual(deliverables[2].find("a").get("href"),
                         "https://github.com/darknight-007/ros2_orb_slam3")
        self.assertEqual(deliverables[4].find("a").get("href"),
                         "https://github.com/darknight-007/dreams-lab-portal/tree/main/course/ses598-2027")
        twins = "https://github.com/DREAMS-lab/digital-twins"
        links = [a.attrib["href"] for a in section.findall("details//a")]
        for href in (
            twins + "/tree/main/udrone/experiments/results/interstellar_vision_20261205/episode_04",
            twins + "/blob/main/moonfall/POST_DOCK.md", "#report-substrate",
        ):
            self.assertIn(href, links)
        report, = self.page.findall(".//*[@id='report-substrate']")
        self.assertEqual(report.find(".//a").attrib["href"],
                         "https://github.com/DREAMS-lab/deepgis/blob/master/manuscripts/"
                         "dreams-substrate-techreport/dreams_substrate_techreport.pdf")

    def test_schedule_deliverables_match_the_grading_plan(self):
        tasks = [text(div) for div in self.page.findall(".//section[@id='schedule']//div[@class='assignment']")]
        self.assertEqual(len(tasks), len(MODULES))
        for i, words in (
            (0, ("A1", "Kalman", "Feb 2, 2027", "A2", "Feb 16, 2027")),
            (1, ("A3", "ORB-SLAM3", "Feb 23, 2027")),
            (2, ("A4", "held-out")), (3, ("A5", "required", "equal budgets", "held-out")),
            (4, ("Midterm checkpoint",)), (5, ("Midterm challenge", "checkpoint", "Mar 25, 2027", "proposal")),
            (6, ("A6", "Apr 15, 2027")),
            (7, ("Final group project",)),
        ):
            for word in words:
                with self.subTest(module=MODULES[i][0], word=word):
                    self.assertIn(word.lower(), tasks[i].lower())

    def test_quiz_prompts_options_and_answer_visibility(self):
        pages = [("anonymous", self.page)]
        for role in ("student", "staff"):
            # Unsaved auth users exercise the real request template context without
            # creating sessions/users in a database.
            request = RequestFactory().get(self.path)
            request.user = get_user_model()(username=role, is_staff=(role == "staff"))
            response = resolve(self.path).func(request)
            self.assertEqual(response.status_code, 200)
            pages.append((role, element(parse_html(response.content.decode()))))

        for role, page in pages:
            quizzes = page.findall(".//section[@id='schedule']//details[@class='mcq']")
            self.assertEqual(len(quizzes), len(MODULES))
            self.assertEqual(len(self.modules), len(MODULES))
            for quiz, module in zip(quizzes, self.modules):
                questions = quiz.findall("ol/li")
                self.assertEqual(len(questions), len(module["mcq"]))
                for question, item in zip(questions, module["mcq"]):
                    with self.subTest(role=role, question=item["q"]):
                        self.assertIn(item["q"], text(question))
                        options = question.findall("ol/li")
                        self.assertEqual([text(li) for li in options], item["options"])
                        marked = [i for i, li in enumerate(options) if "answer" in li.get("class", "").split()]
                        self.assertEqual(marked, [item["answer"]] if role == "staff" else [])
