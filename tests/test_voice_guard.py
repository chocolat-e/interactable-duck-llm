import json
import unittest
from unittest.mock import Mock

from voice_guard import GuardedPlanner, reference_actions


class VoiceGuardTests(unittest.TestCase):
    def test_cm_and_compound(self):
        self.assertEqual(reference_actions('thẳng 20cm, rẽ phải'), [
            {'type':'walk','direction':'forward','distance_m':.2},
            {'type':'turn','direction':'right','degrees':90}])
        self.assertEqual(reference_actions('đi thẳng hai mươi centimet rồi quay trái')[0]['distance_m'], .2)
        self.assertEqual(reference_actions('walk forward 0.2 meters then turn left')[1]['direction'], 'left')

    def test_known_asr_homophone_after_explicit_distance(self):
        expected = [
            {'type':'walk','direction':'forward','distance_m':.2},
            {'type':'turn','direction':'right','degrees':90},
        ]
        chat = Mock(return_value={'message':{'content':json.dumps({
            'understood':True,'reply':'Walk and turn','actions':expected})}})
        events = []
        planner = GuardedPlanner(chat=chat, emit=events.append)
        self.assertEqual(reference_actions('đi thẳng hai mươi xăngtimét rẽ phải'), expected)
        self.assertEqual(planner.plan('đi thẳng hai mươi xăngtimét dễ phải.')['actions'], expected)
        self.assertEqual(events[0]['event'], 'guard_asr_corrected')
        for unclear in ('dễ phải', 'đi thẳng dễ phải', 'không đi thẳng 20 cm dễ phải',
                        'đi thẳng 20 cm dễ phải rồi bay'):
            self.assertFalse(planner.plan(unclear)['understood'])
        self.assertEqual(chat.call_count, 1)

    def test_fast_path_preserves_validated_semantics_without_ollama(self):
        chat = Mock(side_effect=AssertionError('Ollama must not be called'))
        events = []
        planner = GuardedPlanner(chat=chat, emit=events.append, use_llm=False)
        plan = planner.plan('đi theo hình vuông cạnh 20 cm')
        self.assertEqual(plan['actions'], reference_actions('đi theo hình vuông cạnh 20 cm'))
        self.assertEqual(events[-1]['event'], 'guard_fast_path')
        self.assertEqual(planner.plan('làm lại')['actions'], plan['actions'])
        self.assertFalse(planner.plan('nhảy lên')['understood'])
        self.assertFalse(planner.plan('làm lại')['understood'])
        chat.assert_not_called()

    def test_guarded_llm_requests_do_not_resend_previous_plans(self):
        chat = Mock(return_value={'message':{'content':json.dumps({
            'understood':True,'reply':'Walk','actions':[{'type':'walk','direction':'forward','distance_m':.3}]})}})
        planner = GuardedPlanner(chat=chat)
        planner.plan('đi thẳng')
        planner.plan('đi thẳng')
        self.assertEqual(len(chat.call_args.kwargs['messages']), 2)
        self.assertEqual(planner.plan('làm lại')['actions'], reference_actions('đi thẳng'))
        self.assertEqual(chat.call_count, 2)

    def test_repetitions_and_sign(self):
        self.assertEqual(reference_actions('quay phải bốn lần'), [{'type':'turn','direction':'right','degrees':90}]*4)
        self.assertEqual(reference_actions('nhìn sang phải'), [{'type':'look','yaw_deg':-20,'pitch_deg':0}])
        self.assertIsNone(reference_actions('quay trái 13 lần'))
        self.assertIsNone(reference_actions('đi thẳng 0 m'))

    def test_garbled_actual_examples_reject_before_llm(self):
        chat = Mock()
        planner = GuardedPlanner(chat=chat)
        for text in ('Thôi chạy 4 lần.', 'Đi thẳng hơn 1 xung quanh niết, rẽ phải đi thẳng.'):
            result = planner.plan(text)
            self.assertFalse(result['understood'])
            self.assertEqual(result['actions'], [])
        chat.assert_not_called()

    def test_corrects_inconsistent_plan_and_history(self):
        chat = Mock(return_value={'message':{'content':json.dumps({'understood':True,'reply':'I turn four times','actions':[{'type':'turn','direction':'left','degrees':90}]})}})
        events = []
        planner = GuardedPlanner(chat=chat, emit=events.append)
        result = planner.plan('quay phải 4 lần')
        self.assertEqual(result['actions'], [{'type':'turn','direction':'right','degrees':90}]*4)
        self.assertEqual(events[-1]['event'], 'guard_corrected')
        self.assertEqual(planner.plan('làm lại')['actions'], result['actions'])
        self.assertEqual(chat.call_count, 1)

    def test_posture_commands_and_sequences(self):
        actions = [{'type':'sit'}, {'type':'wait','duration_s':2.0}, {'type':'stand'}]
        for text in ('Vịt ơi, ngồi xuống rồi đợi hai giây rồi đứng dậy',
                     'ngồi xuống đợi hai giây đứng lên',
                     'sit down then wait 2 seconds then stand up'):
            with self.subTest(text=text):
                self.assertEqual(reference_actions(text), actions)
                plan = GuardedPlanner(use_llm=False).plan(text)
                self.assertEqual(plan['actions'], actions)
                self.assertNotIn('Dừng lại', plan['reply'])
                self.assertNotIn('Stop', plan['reply'])
        self.assertIsNone(reference_actions('đứng bằng một chân'))
        self.assertIsNone(reference_actions('không ngồi xuống'))

    def test_never_accepts_partial_unknown_or_stop_mid_plan(self):
        self.assertIsNone(reference_actions('đi thẳng rồi bay'))
        self.assertIsNone(reference_actions('dừng lại rồi đi thẳng'))
        self.assertIsNone(reference_actions('đi thẳng hoặc lùi'))

class CompoundSpeechTests(unittest.TestCase):
    def test_three_square_forms(self):
        pair = [{'type':'walk','direction':'forward','distance_m':.2},
                {'type':'turn','direction':'right','degrees':90}]
        for text in ('Vịt ơi, đi thẳng 20 cm rẽ phải, lặp lại bốn lần',
                     'Đi theo hình vuông cạnh 20 cm',
                     'Walk forward 20 cm then turn right, repeat 4 times',
                     ' '.join(['đi thẳng 20 cm rẽ phải'] * 4),
                     ', '.join(['Vịt ơi, đi thẳng 20 cm rẽ phải'] * 4)):
            with self.subTest(text=text):
                self.assertEqual(reference_actions(text), pair * 4)

    def test_square_defaults_and_limits(self):
        self.assertEqual(len(reference_actions('đi theo hình vuông')), 8)
        self.assertIsNone(reference_actions('đi theo hình vuông cạnh 2 mét'))
        self.assertIsNone(reference_actions('đi thẳng rẽ phải, lặp lại 7 lần'))
        self.assertIsNone(reference_actions('đi thẳng rẽ phải bay'))
        self.assertIsNone(reference_actions('đi thẳng dừng lại, lặp lại 2 lần'))


if __name__ == '__main__':
    unittest.main()
