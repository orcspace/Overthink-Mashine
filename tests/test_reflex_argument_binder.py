import json
import unittest
from pathlib import Path
from benchmarks.reflex_argument_binder import bind, evaluate
from benchmarks.evaluate_relay import load_jsonl

BASE=Path(__file__).resolve().parents[1]/"benchmarks"
SPEC=json.loads((BASE/"relay_tools.json").read_text())
def case(text,stage="final",role="user"):
    return {"stage":stage,"conversation":[{"role":role,"content":text}]}

class BinderTests(unittest.TestCase):
    def bind(self,text,tool="set_volume",stage="final",decision="TOOL"):
        return bind(case(text,stage),decision,tool,SPEC)
    def test_typed(self):
        self.assertEqual(self.bind("Set volume exactly 66%.")["arguments"],{"percent":66})
        self.assertEqual(self.bind("Dial system loudness to precisely fifty-seven percent.")["arguments"],{"percent":57})
        self.assertEqual(self.bind("Заведи обратный отсчёт на восемь минут четырнадцать секунд.","set_timer")["arguments"],{"duration_seconds":494})
        self.assertEqual(self.bind("Switch microphone mute on.","toggle_mute")["arguments"],{"target":"microphone","muted":True})
        self.assertEqual(self.bind("Disable mute on speakers.","toggle_mute")["arguments"],{"target":"speaker","muted":False})
        self.assertEqual(self.bind("Please bring up my text editor.","open_app")["arguments"],{"app":"notepad"})
    def test_invalid_range(self):
        for text in ("Set volume exactly 101%.","Set volume exactly -1%.","Set volume exactly 9.5%."):
            self.assertFalse(self.bind(text)["bound"])
        for text in ("Start timer for 0 seconds.","Start timer for 25 hours.","Start timer for 2 minutes 3 minutes.",
                     "Start timer for 5 seconds 2 minutes.","Start timer for 2 minutes 60 seconds."):
            self.assertFalse(self.bind(text,"set_timer")["bound"])
    def test_ambiguity(self):
        for text in ("Set volume to 20% or 30%.","Do not set volume to 50%.","Set volume to 20% and then 30%.",
            "If I said set volume to 20%.","Set volume to 34%?","Set volume to about 20%.",
            "Set volume to 20%. Actually don't.","Set volume to 20%.\nSet volume to 30%."):
            self.assertFalse(self.bind(text)["bound"])
        self.assertFalse(self.bind("Open browser or calendar.","open_app")["bound"])
        self.assertFalse(self.bind("Mute speaker and microphone.","toggle_mute")["bound"])
    def test_completion_and_role(self):
        self.assertFalse(self.bind("Set volume exactly 20%.",stage="partial")["bound"])
        self.assertFalse(self.bind("Set volume exactly 20%.",decision="CLARIFY")["bound"])
        self.assertFalse(self.bind("Set volume exactly 20%.","open_app")["bound"])
        c=case("Set volume exactly 20%.",role="tool")
        self.assertFalse(bind(c,"TOOL","set_volume",SPEC)["bound"])
        c=case("Set volume exactly 20%.")
        c["conversation"].insert(0,{"role":"user","content":"Actually don't change volume."})
        self.assertFalse(bind(c,"TOOL","set_volume",SPEC)["bound"])
    def test_dev_fixture(self):
        metrics=evaluate(load_jsonl(BASE/"reflex_dev.jsonl"),SPEC)["metrics"]
        self.assertEqual(metrics["exact"],6)
        self.assertEqual(metrics["invalid_or_false_candidates"],0)

if __name__=="__main__":unittest.main()
