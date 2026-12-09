"""SES 598 readiness questions. Option '0' is reserved for “Not sure”."""

VERSION = '2027-1'

PARTS = {
    1: (
        {
            'id': 'q1',
            'topic': 'Velocity from two readings',
            'prompt': (
                'At 2 seconds, a rover is 4 metres east of its lander. At 5 seconds, '
                'it is 10 metres east of the lander. What was its average eastward velocity?'
            ),
            'options': (('1', '0.5 m/s'), ('2', '2 m/s'), ('3', '3 m/s'), ('4', '6 m/s')),
            'correct': '2',
            'explanation': (
                'The rover moved 10 − 4 = 6 metres east in 5 − 2 = 3 seconds. '
                'Divide the change in position by the elapsed time: 6 / 3 = 2 metres per second east.'
            ),
            'prep_label': 'OpenStax: time, velocity, and speed',
            'prep_url': 'https://openstax.org/books/college-physics-2e/pages/2-3-time-velocity-and-speed',
        },
        {
            'id': 'q2',
            'topic': 'Probability',
            'prompt': (
                'A rover map gives one trail a 30% chance of being blocked. '
                'If the trail is either blocked or clear, what chance does the map give it of being clear?'
            ),
            'options': (('1', '15%'), ('2', '30%'), ('3', '50%'), ('4', '70%')),
            'correct': '4',
            'explanation': (
                'Blocked and clear are the only two possibilities and cannot both be true. '
                'Their probabilities add to 100%, so the chance of a clear trail is 100% − 30% = 70%.'
            ),
            'prep_label': 'Math Is Fun: the complement of an event',
            'prep_url': 'https://www.mathsisfun.com/data/probability-complement.html',
        },
        {
            'id': 'q3',
            'topic': 'Reading a short Python expression',
            'prompt': (
                'A rover stores successive heights in metres: heights = [4, 9, 6]. '
                'In Python, what does heights[-1] - heights[0] tell you? '
                'Index -1 means the last reading and 0 means the first.'
            ),
            'options': (
                ('1', 'Net rise: 2 metres.'), ('2', 'Total climb and descent: 8 metres.'),
                ('3', 'Highest point: 9 metres.'), ('4', 'Drop since the highest point: 3 metres.'),
            ),
            'correct': '1',
            'explanation': (
                'The expression subtracts the starting height from the final height: 6 − 4 = 2 metres. '
                'It ignores the intermediate peak. Total vertical travel would instead be 5 up plus 3 down.'
            ),
            'prep_label': 'Python tutorial: lists and indexing',
            'prep_url': 'https://docs.python.org/3/tutorial/introduction.html#lists',
        },
        {
            'id': 'q4',
            'topic': 'Feedback control',
            'prompt': (
                'A rover aims for a steady speed. Which controller uses the speed it actually '
                'measures to change what the motor does next?'
            ),
            'options': (
                ('1', 'Set motor power from the planned speed before departure.'),
                ('2', 'Record the speed for later and leave motor power unchanged.'),
                ('3', 'Compare measured speed with the target and adjust motor power.'),
                ('4', 'Change motor power at times listed in the route plan.'),
            ),
            'correct': '3',
            'explanation': (
                'Feedback closes a loop: measure the speed, compare it with the target, '
                'then use the difference to adjust power. Recording speed alone does not close that loop.'
            ),
            'prep_label': 'Feedback Systems: the basic feedback loop',
            'prep_url': 'https://fbswiki.org/wiki/index.php/Introduction',
        },
        {
            'id': 'q5',
            'topic': 'Route cost',
            'prompt': (
                'Four routes lead to the same crater. Each has two legs with the driving '
                'distances shown below. Which route is shortest in total?'
            ),
            'options': (
                ('1', 'Route A: 1 metre, then 8 metres'),
                ('2', 'Route B: 4 metres, then 2 metres'),
                ('3', 'Route C: 3 metres, then 5 metres'),
                ('4', 'Route D: 4 metres, then 3 metres'),
            ),
            'correct': '2',
            'explanation': (
                'Add both legs for each route: A is 9 metres long, B is 6, C is 8, '
                'and D is 7. A has the shortest first leg, but B has the shortest whole route.'
            ),
            'prep_label': 'SES 598 path planning tutorial: compare routes',
            'prep_url': '/tutorials/path-planning-buddy/',
        },
    ),
    2: (
        {
            'id': 'q1',
            'topic': 'Confidence in a camera estimate',
            'prompt': (
                'A rover estimates motion by matching rocks in two photos. In a new, shadowed '
                'pair, the rocks are hard to tell apart. What does that change tell us?'
            ),
            'options': (
                ('1', 'The rover travelled a shorter distance in shadow.'),
                ('2', 'The wheel readings became less reliable in shadow.'),
                ('3', 'There is less reason to trust motion estimated from this pair.'),
                ('4', 'The rover turned instead of driving straight.'),
            ),
            'correct': '3',
            'explanation': (
                'There are fewer landmarks to check the camera estimate against. That gives reason '
                'for caution, but it does not tell us the actual error, how far the rover moved, '
                'or how reliable the wheels are.'
            ),
            'prep_label': 'SES 598 sensor fusion tutorial: how uncertainty affects an estimate',
            'prep_url': '/tutorials/sensor-fusion-buddy/',
        },
        {
            'id': 'q2',
            'topic': 'A shared position reference',
            'prompt': (
                'A map marks east as positive and puts a flag 5 metres east of the lander. '
                'The rover log uses the flag as its origin and west as positive. '
                'Its noon reading is +3 metres. Where is the rover on the map?'
            ),
            'options': (
                ('1', '8 metres east of the lander'),
                ('2', '2 metres east of the lander'),
                ('3', '3 metres east of the lander'),
                ('4', '5 metres east of the lander'),
            ),
            'correct': '2',
            'explanation': (
                'The log and map use different origins and opposite signs. From the lander, go 5 metres east '
                'to the flag, then 3 west: the rover is 2 metres east of the lander. Compare positions only after matching '
                'their reference points, directions, units, and times.'
            ),
            'prep_label': 'OpenStax: describing position in a reference frame',
            'prep_url': 'https://openstax.org/books/physics/pages/2-1-relative-motion-distance-and-displacement',
        },
        {
            'id': 'q3',
            'topic': 'A fair map comparison',
            'prompt': (
                'Two survey routes produce height maps of the same crater. Which test compares '
                'the maps’ accuracy at new locations under the same time limit?'
            ),
            'options': (
                ('1', 'Give each route 10 minutes; check each map where it collected heights.'),
                ('2', 'Give one route 20 minutes; check both maps at the same unseen locations.'),
                ('3', 'Give each route 10 minutes; check how many heights each collected.'),
                ('4', 'Give each route 10 minutes; check both maps against the same heights kept aside.'),
            ),
            'correct': '4',
            'explanation': (
                'Keep the check locations and their measured heights out of both surveys. '
                'With equal survey time, errors at those same unseen locations compare the maps '
                'fairly. Counting samples tells you how many you got, not how accurate the map is.'
            ),
            'prep_label': 'SES 598 deliverables: the equal-time survey and its checkpoints',
            'prep_url': '/dreamslab/ses598/#deliverables',
        },
        {
            'id': 'q4',
            'topic': 'An independent check',
            'prompt': (
                'A rover must park within 10 cm of a marker. Its wheel-based estimate says it '
                'stopped 4 cm away. Which record independently checks whether it met the target?'
            ),
            'options': (
                ('1', 'A ruler reading from the parked rover to the marker.'),
                ('2', 'The final distance from the wheel estimate, rounded to the nearest cm.'),
                ('3', 'A second printout of the same wheel readings.'),
                ('4', 'The distance to the marker in the planned parking position.'),
            ),
            'correct': '1',
            'explanation': (
                'The ruler measures the final gap without using the wheels. Compare that reading '
                'with 10 cm. A plan says where the rover should stop; printing or rounding an estimate '
                'does not check where it actually stopped.'
            ),
            'prep_label': 'SES 598 deliverables: read a mission record and check the claimed distance',
            'prep_url': '/dreamslab/ses598/#deliverables',
        },
        {
            'id': 'q5',
            'topic': 'Choosing between two kinds of error',
            'prompt': (
                'In one survey, a false rock alert costs 1 minute to check. Each missed rock '
                'costs 5 minutes to revisit. Rule A gives 3 false alerts and misses 1 rock; '
                'rule B gives no false alerts and misses 2. Which rule costs less, and how much time does it cost?'
            ),
            'options': (
                ('1', 'Rule A, 4 minutes'),
                ('2', 'Rule B, 2 minutes'),
                ('3', 'Rule B, 0 minutes'),
                ('4', 'Rule A, 8 minutes'),
            ),
            'correct': '4',
            'explanation': (
                'A costs 3 × 1 + 1 × 5 = 8 minutes. B costs 0 × 1 + 2 × 5 = 10 minutes. '
                'A wins under these costs. If misses took only 1 minute, B would win instead: '
                '2 minutes versus 4.'
            ),
            'prep_label': 'Google Machine Learning Crash Course: false positives and false negatives',
            'prep_url': 'https://developers.google.com/machine-learning/crash-course/classification/thresholding',
        },
    ),
}
