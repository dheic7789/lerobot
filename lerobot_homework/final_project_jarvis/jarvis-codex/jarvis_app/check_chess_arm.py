"""Synthetic teaching, virtual camera, in-memory serial bus. No hardware."""
import json
import tkinter as tk
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest.mock import Mock,patch

import numpy as np
from . import chess_session as session
from . import chess_setup
from .chess_arm import Round,compile_routes,required_poses
from .chess_music import EMPTY,PaperReading,put,WIN,OTHER
from .check_chess_music import GAMES
from .chess_desk import ChessDesk
from .stage.check_recipe import RANGES,DIGEST,PARK,report
from .stage.check_supervised import FakeStageSerial,Instant
from .stage.teaching import build,parse_book
from .wrist_view import WristView
from .robot import RobotError
from .stage.sound import FREQUENCIES


def fixture():
    poses={"park":PARK,"pen_up":(488,500,500,500,500,500),
           "pen_open":(488,512,500,500,500,500),"pen_hold":(488,512,500,500,500,520),
           "carry1":(488,500,500,515,500,520),"board_view":(500,500,500,520,500,520),
           "turn1":(525,500,500,500,500,500),"piano_view":(540,500,500,500,500,500)}
    for i in range(9):
        for c,(dx,dy) in zip("abcd",[(-5,-5),(5,5),(5,-5),(-5,5)]):
            for z,h in (("up",512),("down",522)):
                poses[f"cell{i+1}_{c}_{z}"]=(480+i%3*20+dx,480+i//3*20+dy,h,520,500,520)
    for k in (1,2,3,5,8):
        poses[f"key{k}_up"]=(510+k*6,510,500,500,500,500)
        poses[f"key{k}_down"]=(510+k*6,522,500,500,500,500)
    data=build([(k,report(v)) for k,v in poses.items()],RANGES,DIGEST)
    return parse_book(data,RANGES,DIGEST)


def geometry(xy):
    return dict(resolution=[1280,720],upright_px=xy,sensor_px=[[1279-x,719-y] for x,y in xy])


class Camera:
    def __init__(self,moves):
        self.reference=geometry([[300+150*(i%3),120+150*(i//3)] for i in range(9)])
        self.keyboard=dict(geometry([[300+i*60,300] for i in range(8)]),labels=list("1234567i"))
        self.layout=dict(board=self.reference,piano=self.keyboard)
        cells=EMPTY
        self.readings=[cells]
        for n,k in enumerate(moves):
            if n%2:
                self.readings.append(cells)
            cells=put(cells,k-1,"X" if n%2 else "O")
            self.readings.append(cells)
        self.calls=0

    def board(self,cancel):
        return PaperReading(self.readings.pop(0),self.reference)

    def piano(self,cancel):
        self.calls+=1
        return self.keyboard


class ChessArm(unittest.TestCase):
    def setUp(self):
        self.book=fixture()
        self.routes=compile_routes(self.book)
        self.cam=Camera([1,5,2,3,4,7])
        self.moves=[]

    def run_game(self,notes):
        it=iter(notes)
        def hear(press):
            press()
            return next(it)
        return Round(self.routes,self.cam.layout,self.cam,Event(),
                     lambda point,i:self.moves.append(point),lambda msg:True,
                     lambda *args:None,hear).run()

    def test_all_endings_one_grasp(self):
        self.assertTrue(set(required_poses())<=set(self.book.poses))
        for outcome,moves in GAMES.items():
            self.moves.clear()
            self.cam=Camera(moves)
            score=WIN if outcome=="X" else OTHER
            result=self.run_game(score.keys)
            self.assertEqual(result["moves"],moves)
            self.assertEqual(result["result"],outcome)
            self.assertEqual(result["heard"],score.keys)
            grip=[PARK[-1]]+[p.position[5] for p in self.moves]
            self.assertEqual([(x,y) for x,y in zip(grip,grip[1:]) if x!=y],[(500,520),(520,500)])
            self.assertEqual(self.moves[-1].position,PARK)
            self.assertEqual(self.cam.calls,5)
            self.assertFalse(self.cam.readings)
            self.assertEqual([p.name for p in self.moves if p.name.startswith("key") and p.name.endswith("down")],
                             [f"key{k}_down" for k in score.keys])
            self.assertTrue(all(p.position[5]==520 for p in self.moves if p.name.startswith("cell")))

    def test_gripper_not_a_mark(self):
        import cv2
        from .board_camera import detect
        from .gripper import fingers
        img=np.full((720,1280,3),200,np.uint8)
        for p in (0,180,360,540):
            cv2.line(img,(300,70+p),(840,70+p),(70,70,70),3)
            cv2.line(img,(300+p,70),(300+p,610),(70,70,70),3)
        cv2.circle(img,(570,520),38,(20,20,20),5)
        for x in (390,660):
            cv2.rectangle(img,(x,620),(x+70,719),(20,20,20),-1)
        mask=fingers(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
        self.assertEqual(cv2.connectedComponents(mask)[0],3)
        self.assertFalse(mask[520,532])
        self.assertEqual(detect(img),[""]*7+["O",""])
        cv2.rectangle(img,(390,500),(460,719),(20,20,20),-1)
        with self.assertRaisesRegex(ValueError,"gripper"):detect(img)

    def test_pickup_isolated(self):
        names=("park","pen_up","pen_open","pen_hold")
        partial=build([(n,report(self.book.at(n))) for n in names],RANGES,DIGEST)
        book=parse_book(partial,RANGES,DIGEST)
        with self.assertRaises(ValueError):compile_routes(book)
        paths=compile_routes(book,pen_only=True)
        arm=Round(paths,{},None,Event(),lambda point,i:self.moves.append(point),
                  lambda msg:True,lambda *args:None,None)
        result=arm.run(pen_only=True)
        self.assertEqual(result["task"],"pen_return")
        self.assertEqual([p.name for p in self.moves],["pen_up","pen_open","pen_hold","pen_up",
                                                        "pen_hold","pen_open","pen_up","park"])
        self.assertEqual([p.position[5] for p in self.moves],[500,500,520,520,520,500,500,500])

    def test_paper_no_blind_retry(self):
        self.cam.readings[3]=self.cam.readings[2]
        with self.assertRaises(ValueError):self.run_game([])
        self.assertEqual(sum(p.name=="cell5_a_down" for p in self.moves),1)
        self.assertEqual(self.cam.calls,0)

    def test_moved_key_or_wrong_note(self):
        self.cam.keyboard={**self.cam.keyboard,"upright_px":[[x+20,y] for x,y in self.cam.keyboard["upright_px"]]}
        with self.assertRaisesRegex(ValueError,"偏离"):self.run_game([])
        self.assertFalse(any(p.name.startswith("key") for p in self.moves))
        self.cam=Camera([1,5,2,3,4,7])
        with self.assertRaisesRegex(ValueError,"听音"):self.run_game([3])
        self.assertEqual(sum(p.name.endswith("down") and p.name.startswith("key") for p in self.moves),1)

    def test_note_classifier(self):
        for k,f in enumerate(FREQUENCIES,1):
            audio=.02*np.sin(np.arange(16000)*2*np.pi*f/16000)
            self.assertEqual(session.classify_note(audio,16000),k)
        self.assertIsNone(session.classify_note(np.zeros(16000),16000))

    def test_in_memory_servo_round(self):
        device=FakeStageSerial()
        clock=Instant()
        notes=iter(WIN.keys)
        def listen(press):
            press()
            return next(notes)
        with TemporaryDirectory() as dst,patch.object(session,"load_rig",return_value=(
                self.book,self.routes,self.cam.layout,RANGES)),patch.object(session,"capture",return_value=report()), \
                patch.object(session,"open_bus",return_value=nullcontext(device.bus)) as bus, \
                patch.object(session,"listen_press",side_effect=listen), \
                patch("jarvis_app.stage.supervised.monotonic",side_effect=lambda:clock.clock), \
                patch("jarvis_app.robot.RealRobot._dependencies",side_effect=AssertionError):
            result=session.run_session(Path(dst),"COM99",self.cam,clock,lambda msg:True,
                                       lambda *args:None,authorized=True)
            self.assertEqual(result["result"],"X")
            self.assertEqual(result["moves"],[1,5,2,3,4,7])
            self.assertEqual(bus.call_count,1)
            self.assertFalse(any(device.torque.values()))
            rows=[json.loads(r) for r in next(Path(dst).glob("*.jsonl")).read_text(encoding="utf8").splitlines()]
            self.assertTrue(rows[-1]["released"])
            self.assertEqual(len([r for r in rows if r["status"]=="reached"]),len(self.routes.pickup)*2+27+4+16)

    def test_uncommissioned(self):
        with TemporaryDirectory() as tmp,patch.object(session,"open_bus",side_effect=AssertionError), \
                patch.object(session,"capture",side_effect=AssertionError):
            args=(Path(tmp),"COM99",self.cam,Event(),lambda msg:True,lambda *args:None)
            with self.assertRaises(ValueError):session.run_session(*args)
            with self.assertRaises((ValueError,OSError)):session.run_session(*args,authorized=True)

    def test_teaching_groups_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,pose in self.book.poses.items():
                scene={"board_view":self.cam.reference,"piano_view":self.cam.keyboard}.get(name)
                obj=dict(report=report(pose),scene=scene)
                (root/(name+".json")).write_text(json.dumps(obj),encoding="utf8")
            data,layout=chess_setup.assemble(root,RANGES,DIGEST)
            self.assertEqual(parse_book(data,RANGES,DIGEST).identity,self.book.identity)
            self.assertEqual(layout["piano"],self.cam.keyboard)
            self.assertEqual(layout["board"],self.cam.reference)

    def test_teaching_slip(self):
        with TemporaryDirectory() as tmp,patch.object(chess_setup,"sleep"), \
                patch.object(chess_setup,"capture",side_effect=[report(),report((500,501,500,500,500,500))]), \
                (Path(tmp)/"test.jsonl").open("x") as log:
            with self.assertRaisesRegex(ValueError,"不一致"):
                chess_setup.read_point(Mock(port="COM99"),RANGES,DIGEST,"park",log)

    def test_stop_while_waiting_for_human(self):
        device=FakeStageSerial()
        clock=Instant()
        approvals=iter([True,True,True,False])
        with TemporaryDirectory() as dst,patch.object(session,"load_rig",return_value=(
                self.book,self.routes,self.cam.layout,RANGES)),patch.object(session,"capture",return_value=report()), \
                patch.object(session,"open_bus",return_value=nullcontext(device.bus)), \
                patch("jarvis_app.stage.supervised.monotonic",side_effect=lambda:clock.clock):
            with self.assertRaisesRegex(ValueError,"停止"):
                session.run_session(Path(dst),"COM99",self.cam,clock,lambda msg:next(approvals),
                                    lambda *args:None,authorized=True)
            self.assertFalse(any(device.torque.values()))
            rows=[json.loads(r) for r in next(Path(dst).glob("*.jsonl")).read_text(encoding="utf8").splitlines()]
            self.assertEqual(rows[-1]["status"],"failed")
            self.assertTrue(rows[-1]["released"])
            self.assertFalse(any(r.get("phase","").startswith("cell") for r in rows))

    def test_confirmation_not_automatic(self):
        view=WristView()
        view.frame=np.full((720,1280,3),126,np.uint8)
        view.stamp=monotonic()
        view.seq=1
        root=tk.Tk()
        root.withdraw()
        desk=ChessDesk(root,view,(Path("."),"COM99",False))
        try:
            with patch.object(session,"run_session",side_effect=AssertionError) as run:
                desk.take(object())
                root.update()
                run.assert_not_called()
                self.assertFalse(desk.busy)
        finally:
            desk.close()

    def test_live_preview_without_hardware(self):
        view=WristView()
        view.frame=np.full((720,1280,3),126,np.uint8)
        view.stamp=monotonic()
        view.seq=1
        root=tk.Tk()
        root.attributes("-alpha",0)
        desk=ChessDesk(root,view)
        try:
            root.update()
            root.after_cancel(desk.view_timer)
            desk.show_camera()
            root.update()
            self.assertGreater(desk.live_photo.width(),300)
            self.assertGreater(desk.board.winfo_width(),200)
        finally:
            desk.close()
        self.assertTrue(view.stop.is_set())

    def test_cell_trial_isolated(self):
        names=("park","pen_up","pen_open","pen_hold","carry1","board_view") + tuple(
            f"cell5_{c}_{z}" for c in "abcd" for z in ("up","down")
        )
        partial=build([(n,report(self.book.at(n))) for n in names],RANGES,DIGEST)
        book=parse_book(partial,RANGES,DIGEST)
        with self.assertRaises(ValueError):compile_routes(book)
        paths=compile_routes(book,trial="cell5")
        cam=Camera([])
        drawn=EMPTY[:4]+("X",)+EMPTY[5:]
        cam.readings=[EMPTY,EMPTY,drawn]
        arm=Round(paths,cam.layout,cam,Event(),lambda point,i:self.moves.append(point),
                  lambda msg:True,lambda *args:None,None)
        result=arm.run(trial="cell5")
        self.assertEqual(result["task"],"cell_trial")
        self.assertEqual(result["cell"],5)
        self.assertTrue(result["mark_verified"])
        self.assertEqual(self.moves[-1].position,PARK)
        grip=[PARK[-1]]+[p.position[5] for p in self.moves]
        self.assertEqual([(x,y) for x,y in zip(grip,grip[1:]) if x!=y],[(500,520),(520,500)])

        # Faint/missing mark must still put the pen back safely instead of dropping it mid-air.
        self.moves.clear()
        cam2=Camera([])
        cam2.readings=[EMPTY,EMPTY,EMPTY]
        arm2=Round(paths,cam2.layout,cam2,Event(),lambda point,i:self.moves.append(point),
                   lambda msg:True,lambda *args:None,None)
        result2=arm2.run(trial="cell5")
        self.assertFalse(result2["mark_verified"])
        self.assertEqual(self.moves[-1].position,PARK)

        # Occupied target cell must be rejected before drawing.
        self.moves.clear()
        cam3=Camera([])
        cam3.readings=[put(EMPTY,4,"O")]
        arm3=Round(paths,cam3.layout,cam3,Event(),lambda point,i:self.moves.append(point),
                   lambda msg:True,lambda *args:None,None)
        with self.assertRaisesRegex(ValueError,"已有笔迹"):
            arm3.run(trial="cell5")
        self.assertFalse(any(p.name.startswith("cell5") for p in self.moves))

    def test_key_trial_isolated(self):
        names=("park","turn1","piano_view","key1_up","key1_down")
        partial=build([(n,report(self.book.at(n))) for n in names],RANGES,DIGEST)
        book=parse_book(partial,RANGES,DIGEST)
        with self.assertRaises(ValueError):compile_routes(book)
        paths=compile_routes(book,trial="key1")
        cam=Camera([])
        def hear_ok(press):
            press()
            return 1
        arm=Round(paths,cam.layout,cam,Event(),lambda point,i:self.moves.append(point),
                  lambda msg:True,lambda *args:None,hear_ok)
        result=arm.run(trial="key1")
        self.assertEqual(result["task"],"key_trial")
        self.assertEqual(result["key"],1)
        self.assertEqual(result["heard"],1)
        self.assertTrue(result["pitch_verified"])
        self.assertEqual(self.moves[-1].position,PARK)
        self.assertTrue(all(p.position[5]==500 for p in self.moves))

        # Wrong pitch must still return home safely and report pitch_verified=False.
        self.moves.clear()
        def hear_wrong(press):
            press()
            return 3
        arm2=Round(paths,cam.layout,cam,Event(),lambda point,i:self.moves.append(point),
                   lambda msg:True,lambda *args:None,hear_wrong)
        result2=arm2.run(trial="key1")
        self.assertFalse(result2["pitch_verified"])
        self.assertEqual(result2["heard"],3)
        self.assertEqual(self.moves[-1].position,PARK)

        # Shifted piano must stop before pressing.
        self.moves.clear()
        cam.keyboard={**cam.keyboard,"upright_px":[[x+20,y] for x,y in cam.keyboard["upright_px"]]}
        arm3=Round(paths,cam.layout,cam,Event(),lambda point,i:self.moves.append(point),
                   lambda msg:True,lambda *args:None,hear_ok)
        with self.assertRaisesRegex(ValueError,"偏离"):
            arm3.run(trial="key1")
        self.assertFalse(any(p.name.startswith("key1") for p in self.moves))

    def test_load_rig_incremental_points_for_trials(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            pts=root/"points"
            pts.mkdir()
            (root/"ranges.json").write_text(json.dumps({str(k):list(v) for k,v in RANGES.items()}),encoding="utf8")
            (root/"arm.json").write_text("{}",encoding="utf8")
            (root/"jaw.json").write_text("{}",encoding="utf8")
            for name in ("park","pen_up","pen_open","pen_hold","carry1","board_view",
                         "turn1","piano_view","key1_up","key1_down") + tuple(
                             f"cell5_{c}_{z}" for c in "abcd" for z in ("up","down")
                         ):
                scene={"board_view":self.cam.reference,"piano_view":self.cam.keyboard}.get(name)
                (pts/(name+".json")).write_text(json.dumps(dict(report=report(self.book.at(name)),scene=scene)),
                                                encoding="utf8")
            with patch.object(session,"joint_trials"),patch.object(session,"load_ranges",return_value=(RANGES,DIGEST)):
                for target in ("pen","cell5","key1"):
                    book,routes,layout,_=session.load_rig(root,"COM99",trial=target)
                    self.assertEqual(book.port,"COM99")
                    if target=="cell5":
                        self.assertEqual(layout["board"],self.cam.reference)
                        self.assertTrue(routes.draws[4])
                    elif target=="key1":
                        self.assertEqual(layout["piano"],self.cam.keyboard)
                        self.assertIn(1,routes.keys)
                with self.assertRaises((OSError,ValueError)):
                    session.load_rig(root,"COM99")

    def test_in_memory_trials_write_readback_evidence(self):
        drawn=EMPTY[:4]+("X",)+EMPTY[5:]
        cases=[
            ("pen",[],None),
            ("cell5",[EMPTY,EMPTY,drawn],None),
            ("key1",[],1),
        ]
        for target,readings,heard_note in cases:
            device=FakeStageSerial()
            clock=Instant()
            cam=Camera([])
            cam.readings=list(readings)
            routes=compile_routes(self.book,trial=target)
            def listen(press,note=heard_note):
                press()
                return note
            with TemporaryDirectory() as dst,patch.object(session,"load_rig",return_value=(
                    self.book,routes,cam.layout,RANGES)),patch.object(session,"capture",return_value=report()), \
                    patch.object(session,"open_bus",return_value=nullcontext(device.bus)), \
                    patch.object(session,"listen_press",side_effect=listen), \
                    patch("jarvis_app.stage.supervised.monotonic",side_effect=lambda:clock.clock), \
                    patch("jarvis_app.robot.RealRobot._dependencies",side_effect=AssertionError):
                result=session.run_session(Path(dst),"COM99",cam,clock,lambda msg:True,
                                           lambda *args:None,authorized=True,trial=target)
                self.assertFalse(any(device.torque.values()))
                ev_path=Path(dst)/result["evidence_file"]
                self.assertTrue(ev_path.is_file())
                ev=json.loads(ev_path.read_text(encoding="utf8"))
                self.assertEqual(ev["kind"],"chess_trial_evidence")
                self.assertEqual(ev["target"],target)
                self.assertEqual(ev["position_after_release"],list(PARK))
                self.assertTrue(ev["torque_release_confirmed"])
                self.assertFalse(ev["operator_verified"])
                rows=[json.loads(r) for r in next(Path(dst).glob("round-*.jsonl")).read_text(encoding="utf8").splitlines()]
                self.assertEqual(rows[-1]["status"],"completed")
                self.assertEqual(rows[-1]["trial"],target)
                self.assertEqual(rows[-1]["position_after_release"],list(PARK))

    def test_cli_and_ui_trial_modes(self):
        from contextlib import redirect_stderr
        import io
        from . import chess_desk
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as ctx:
            chess_desk.main(["--cell-test","5","--dry-run"])
        self.assertEqual(ctx.exception.code,2)
        view=WristView()
        view.frame=np.full((720,1280,3),126,np.uint8)
        view.stamp=monotonic()
        view.seq=1
        for mode,expected_text in (("cell5","验收第 5 格 X"),("key8","验收第 i 键"),("pen","验收取放笔")):
            root=tk.Tk()
            root.withdraw()
            desk=ChessDesk(root,view,(Path("."),"COM99",mode))
            try:
                self.assertEqual(desk.scan.cget("text"),expected_text)
                if mode=="cell5":
                    # Single-cell trial renders an X on an otherwise empty board without game-order errors.
                    desk.game.board=EMPTY[:4]+("X",)+EMPTY[5:]
                    desk.refresh()
            finally:
                desk.close()
