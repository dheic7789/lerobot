"""No serial device, camera, API, audio device or microphone is used."""
from itertools import product
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import time
import tkinter as tk

import numpy as np
from .chess_music import (COURSE, Game, GridReading, WIN, OTHER, EMPTY, judge, ending, decide_move,
                          rules, put, scan_board)
from .concert import waveform, listen
from .chess_desk import ChessDesk


GAMES={"X":[1,5,9,3,2,7],"O":[1,5,9,3,7,4,8],"draw":[1,5,2,3,7,4,6,9,8]}


class RulesTest(unittest.TestCase):
    def test_reply_and_human_move_in_one_photo(self):
        game=Game()
        game.human(0)
        game.suggest(4)
        game.observe_reply(("O","O","","","X","","","",""))
        game.suggest(decide_move(game.board)[0])
        self.assertEqual(game.pending,2)
        for invalid in (("O","O","","O","X","X","","",""),
                        ("O","","X","O","X","","O","",""),
                        ("O","O","X","","X","","","","")):
            with self.assertRaises(ValueError):
                game.observe_reply(invalid)
            self.assertEqual((game.moves,game.pending),([0,4,1],2))
        game.observe_reply(("O","O","X","O","X","","","",""))
        game.suggest(decide_move(game.board)[0])
        self.assertEqual(game.pending,6)
        self.assertFalse(game.outcome[0])
        with self.assertRaises(ValueError):
            game.observe_reply(("O","O","X","O","X","","X","","O"))
        game.observe(("O","O","X","O","X","","X","",""))
        self.assertEqual(game.outcome[0],"X")
        self.assertEqual(ending(game.board),WIN)

    def test_faint_pen_and_colored_shadow(self):
        import cv2
        from .board_camera import _cell_mark
        # A dark reddish shadow can have high HSV saturation and little chroma.
        shadow=np.full((140,140,3),(40,41,59),np.uint8)
        cv2.ellipse(shadow,(70,70),(40,46),0,0,360,(37,38,54),6)
        self.assertEqual(_cell_mark(shadow),"")
        paper=np.full_like(shadow,149)
        cv2.ellipse(paper,(70,70),(43,49),0,0,360,(136,136,136),6)
        self.assertEqual(_cell_mark(paper),"O")
        cv2.line(paper,(132,10),(132,130),(122,122,122),2)
        self.assertEqual(_cell_mark(paper),"O")

    def test_bright_camera_start(self):
        import cv2
        from . import board_camera as cam
        bright=np.full((320,480,3),252,np.uint8)
        settled=np.full_like(bright,145)
        with patch.object(cam,"named_camera",return_value=1),patch.object(cv2,"VideoCapture") as factory:
            dev=factory.return_value
            dev.get.return_value=cv2.CAP_DSHOW
            dev.read.side_effect=[(True,bright)]*23+[(True,settled)]*5
            frames=cam._read_frames("dshow")
            self.assertTrue(all(frame is settled for frame in frames))
            self.assertEqual(len(frames),5)
            dev.release.assert_called_once()
        with patch.object(cam,"video_frames",return_value=[bright]*3):
            with self.assertRaisesRegex(ValueError,"highlights"):
                cam.scan(dict(camera="GENERAL WEBCAM",centers=True))

    def test_shadow_and_gripper_touching_board(self):
        import cv2
        from .board_camera import detect
        img=np.full((720,1280),198,np.uint8)
        for p in (0,180,360,540):
            cv2.line(img,(300,70+p),(840,70+p),140,3)
            cv2.line(img,(300+p,70),(300+p,610),140,3)
        cv2.ellipse(img,(390,160),(48,42),-10,0,360,149,4)
        cv2.fillConvexPoly(img,np.int32([[396,609],[481,609],[403,719],[100,719]]),16)
        img=img*np.linspace(1.26,.32,1280)[None,:]+np.random.default_rng(22).normal(0,2,img.shape)
        img=cv2.cvtColor(np.clip(img,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
        self.assertEqual(detect(img),["O"]+[""]*8)
        with self.assertRaises(ValueError):detect(img[135:])

    def test_rotated_wrist_targets(self):
        import cv2
        from . import board_camera as cam
        from .chess_music import pixel_plan
        grid=np.full((540,540,3),245,np.uint8)
        for p in (45,195,345,495):
            cv2.line(grid,(45,p),(495,p),(0,0,0),4)
            cv2.line(grid,(p,45),(p,495),(0,0,0),4)
        cv2.circle(grid,(120,120),34,(15,15,15),6)
        raw=cv2.rotate(grid,cv2.ROTATE_180)
        request={"camera":"GENERAL WEBCAM","centers":True}
        with patch.object(cam,"video_frames",return_value=[raw]*3):
            reading=cam.scan(request)
        self.assertEqual(reading["board"],["O"]+[""]*8)
        target=pixel_plan(reading,[0])[0]
        np.testing.assert_allclose(target["upright_px"],[120,120],atol=4)
        np.testing.assert_allclose(target["sensor_px"],[419,419],atol=4)
        with patch.object(cam,"video_frames",return_value=[np.roll(raw,i*13,axis=1) for i in range(-2,3)]):
            with self.assertRaisesRegex(ValueError,"unstable"):cam.scan(request)

    def test_keyboard_reacquisition(self):
        from . import toy_piano
        from .chess_music import melody_pixels
        frame=np.zeros((300,600,3),np.uint8)
        row=np.array([[70.+i*50,110.] for i in range(8)])
        with patch.object(toy_piano,"locate",side_effect=[row,ValueError("piano_missing"),row,row]):
            keyboard=toy_piano.read_keys([frame]*4)
        self.assertEqual([k["number"] for k in melody_pixels(WIN,keyboard)],[1,3,5,8])
        self.assertEqual(melody_pixels(WIN,keyboard)[-1]["sensor_px"],[179,189])
        with patch.object(toy_piano,"locate",side_effect=[row,row,row,row+15]):
            with self.assertRaisesRegex(ValueError,"piano_unstable"):toy_piano.read_keys([frame]*4)
        with self.assertRaises(ValueError):melody_pixels(OTHER,dict(keyboard,labels=list("1234567")))

    def test_wrist_camera_protocol_without_hardware(self):
        from .audio.process import run_text_process
        python=COURSE.parent/".venv/Scripts/python.exe"
        if not python.is_file():
            import sys
            if not (Path(__file__).resolve().parents[1]/"vendor").is_dir():
                self.skipTest("需要课程 OpenCV 环境")
            python = Path(sys.executable)
        code="""from pathlib import Path
import sys
from unittest.mock import patch
from subprocess import CompletedProcess
sys.path.insert(0,str(Path.cwd()/'jarvis_app'))
if (Path.cwd()/'vendor').is_dir():
    sys.path.insert(0,str(Path.cwd()/'vendor'))
import board_camera as cam
import cv2
import numpy as np
from types import SimpleNamespace
def devices(api):
    names=['Integrated Camera','GENERAL WEBCAM']
    if api==cv2.CAP_DSHOW:
        names.reverse()
    return [SimpleNamespace(cam_idx=i,cam_name=name,backend=api) for i,name in enumerate(names)]
with patch.object(cv2.videoio_registry,'enumerateDevices',side_effect=devices) as enum,patch.object(cv2,'VideoCapture') as factory:
    device=factory.return_value
    device.read.return_value=(True,np.full((48,64,3),120,dtype=np.uint8))
    for name,idx,api in [('dshow',0,cv2.CAP_DSHOW),('msmf',1,cv2.CAP_MSMF)]:
        device.reset_mock()
        device.get.return_value=api
        assert len(cam.video_frames(name))==5
        device.open.assert_called_once_with(idx,api)
        device.release.assert_called_once()
    for rows in ([],devices(cv2.CAP_DSHOW)*2):
        factory.reset_mock()
        enum.side_effect=lambda api:rows
        try:cam.video_frames('dshow')
        except ValueError as e:assert str(e)=='missing'
        else:raise AssertionError('wrong camera')
        factory.assert_not_called()
    enum.side_effect=[devices(cv2.CAP_DSHOW),[]]
    try:cam.video_frames('dshow')
    except ValueError:pass
    else:raise AssertionError('unplugged')
    device.read.assert_not_called()
    device.release.assert_called_once()
paper=np.full((540,540,3),245,np.uint8)
for pos in (45,195,345,495):
    cv2.line(paper,(45,pos),(495,pos),(0,0,0),4)
    cv2.line(paper,(pos,45),(pos,495),(0,0,0),4)
png=cv2.imencode('.png',paper)[1].tobytes()
with patch.object(cam.subprocess,'run',return_value=CompletedProcess([],0,png*5,b'')) as run:
    assert cam.scan({'camera':'GENERAL WEBCAM','backend':'winrt'})=={'board':['']*9}
    assert run.call_count==1
    for req in ({'index':0},{'camera':'Integrated Camera'},{}):
        try:cam.scan(req)
        except ValueError:pass
        else:raise AssertionError(req)
    assert run.call_count==1
    run.return_value=CompletedProcess([],1,b'',b'camera initialize 0x80070005')
    try:cam.scan({'camera':'GENERAL WEBCAM','backend':'winrt'})
    except ValueError as e:assert str(e)=='access'
    else:raise AssertionError('access')
with patch.object(cam,'video_frames',return_value=[np.full((360,640,3),75,dtype=np.uint8)]*5) as frames:
    result=cam.scan({'camera':'GENERAL WEBCAM'})
    assert result['grid']['resolution']==[640,360]
    assert result['grid']['inner_corners']==0
    frames.assert_called_once_with('dshow')
print('ok')
"""
        self.assertEqual(run_text_process([str(python),"-P","-E","-X","utf8","-c",code],
                         "",Event(),15,"测试相机协议",cwd=Path(__file__).resolve().parents[1]).strip(),"ok")

    def test_calibration_paper_cannot_play_a_move(self):
        path=COURSE.parent/"第6周-视觉伺服/patterns/checkerboard_9x6_25mm.png"
        if not path.exists():self.skipTest("缺少课程格子纸")
        grid=scan_board({"file":str(path)},Event())
        self.assertIsInstance(grid,GridReading)
        self.assertEqual((grid.cols,grid.rows),(9,6))
        self.assertGreater(grid.margin,0)

    def test_camera_roll_one_new_snapshot(self):
        import os
        if os.name!="nt":self.skipTest("Windows only")
        from .camera_roll import next_photo
        from .robot import Cancelled
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            old=folder/"WIN_old.jpg"
            old.write_bytes(b"old")
            current=folder/"WIN_20261215_172234_Pro.jpg"
            def shutter():
                time.sleep(.08)
                old.write_bytes(b"updated")
                (folder/"other.jpg").write_bytes(b"other")
                current.write_bytes(b"photo")
            self.assertEqual(next_photo(Event(),folder=folder,launch=shutter,timeout=3),current)
            event=Event()
            with self.assertRaises(Cancelled):
                next_photo(event,folder=folder,launch=event.set,timeout=2)
            with self.assertRaises(ValueError):
                next_photo(Event(),folder=folder,launch=lambda:None,timeout=.1)

    def test_empty_paper_and_confirmed_reply(self):
        root=tk.Tk()
        root.withdraw()
        marks=put(EMPTY,0,"O")
        try:
            with patch("jarvis_app.chess_desk.read_wrist",side_effect=[EMPTY,marks,put(marks,4,"X")]) as shutter:
                desk=ChessDesk(root)
                self.assertFalse(shutter.called)
                for expected in ([],[0],[0,4]):
                    desk.take()
                    until=time.monotonic()+3
                    while desk.busy and time.monotonic()<until:
                        root.update()
                        time.sleep(.01)
                    self.assertEqual(desk.game.moves,expected)
                    self.assertTrue(desk.paper)
                    if expected==[0]:self.assertEqual(desk.game.pending,4)
                self.assertEqual(shutter.call_count,3)
        finally:
            desk.close()

    def test_no_paper_does_not_play(self):
        from .chess_music import FrameReading
        root=tk.Tk()
        root.withdraw()
        try:
            with patch("jarvis_app.chess_desk.read_wrist",return_value=FrameReading(1280,720,27.5)) as read:
                desk=ChessDesk(root)
                self.assertFalse(read.called)
                desk.take()
                until=time.monotonic()+3
                while desk.busy and time.monotonic()<until:
                    root.update()
                    time.sleep(.01)
                self.assertIn("1280×720",desk.note.cget("text"))
                self.assertFalse(desk.paper)
                self.assertEqual(desk.game.moves,[])
                read.assert_called_once()
        finally:
            desk.close()

    def test_paper_to_fresh_key_positions(self):
        import json
        from .chess_music import PaperReading
        root=tk.Tk()
        root.withdraw()
        desk=ChessDesk(root)
        def wait():
            until=time.monotonic()+3
            while desk.busy and time.monotonic()<until:
                root.update()
                time.sleep(.01)
            self.assertFalse(desk.busy)
        def coords(points):
            return dict(resolution=[640,480],upright_px=points,
                        sensor_px=[[639-x,479-y] for x,y in points])
        grid=coords([[100+130*(i%3),80+130*(i//3)] for i in range(9)])
        def keyboard(x):
            return dict(labels=list("1234567i"),**coords([[x+i*50,110] for i in range(8)]))
        try:
            with tempfile.TemporaryDirectory() as tmp,patch("jarvis_app.chess_desk.PROJECT",Path(tmp)), \
                    patch("jarvis_app.chess_desk.read_wrist") as camera, \
                    patch("jarvis_app.chess_desk.find_piano",side_effect=[keyboard(40),keyboard(110)]), \
                    patch("jarvis_app.chess_desk.perform",return_value=WIN.keys) as audio:
                desk.locate_keys()
                wait()
                for n,move in enumerate(GAMES["X"]):
                    board=put(desk.game.board,move-1,"X" if n%2 else "O")
                    camera.return_value=PaperReading(board,grid)
                    desk.take()
                    wait()
                self.assertEqual(desk.game.outcome[0],"X")
                self.assertEqual([x["number"] for x in desk.x_targets],[5,3,7])
                desk.take()
                wait()
                logs=[json.loads(p.read_text(encoding="utf8")) for p in Path(tmp).rglob("*.json")]
                plan=next(record for record in logs if "piano_targets" in record)
                self.assertEqual(plan["piano_targets"][-1]["upright_px"],[460,110])
                self.assertFalse(plan["arm_motion"])
                self.assertEqual(audio.call_count,1)
        finally:
            desk.close()

    def test_all_boards(self):
        reached=set()
        def visit(board):
            if board in reached:return
            reached.add(board)
            if rules.winner(board) or not rules.available(board):return
            for i in rules.available(board):
                mark="O" if board.count("X")==board.count("O") else "X"
                visit(board[:i]+(mark,)+board[i+1:])
        visit(EMPTY)
        self.assertEqual(len(reached),5478)
        for b in product(("","X","O"),repeat=9):
            if b not in reached:
                with self.assertRaises(ValueError):judge(b)
            else:
                result,_=judge(b)
                self.assertEqual(result,rules.winner(b) or ("" if "" in b else "draw"))

    def test_jarvis_blocks_a_human_win(self):
        self.assertEqual(decide_move(("O","O","","","X","","","",""))[0],2)
        self.assertEqual(decide_move(("O","O","","X","X","","","","O"))[0],5)

    def test_all_endings_with_paper_confirmation(self):
        for outcome,moves in GAMES.items():
            g=Game()
            for n,k in enumerate(moves):
                self.assertFalse(g.outcome[0])
                if n%2:
                    idx,_=decide_move(g.board)
                    self.assertEqual(idx,k-1)
                    g.suggest(idx)
                g.observe(put(g.board,k-1,"X" if n%2 else "O"))
            self.assertEqual(g.outcome[0],outcome)
            self.assertEqual(ending(g.board),WIN if outcome=="X" else OTHER)

    def test_reject_stale_or_wrong_camera(self):
        g=Game()
        g.human(0)
        g.suggest(4)
        for b in [g.board,put(g.board,2,"X"),EMPTY,("O","X","O")+("",)*6]:
            with self.assertRaises(ValueError):g.observe(b)
        self.assertEqual(g.moves,[0])
        self.assertEqual(g.pending,4)
        with self.assertRaises(ValueError):ending(g.board)

    def test_hand_drawn_grid(self):
        import cv2
        from .board_camera import detect
        for red,blue in (((0,0,210),(210,0,0)),((32,32,32),(32,32,32))):
            img=np.full((640,640,3),240,np.uint8)
            for pos in [50,219,414,590]:
                cv2.line(img,(50,pos),(590,pos),(25,25,25),4)
                cv2.line(img,(pos,50),(pos,590),(25,25,25),4)
            self.assertEqual(tuple(detect(img)),EMPTY)
            board=EMPTY
            for n,i in enumerate(GAMES["X"]):
                x=140+180*((i-1)%3)
                y=140+180*((i-1)//3)
                if n%2==0:
                    cv2.ellipse(img,(x,y),(44,50),10,0,360,red,5)
                else:
                    for sign in (1,-1):
                        cv2.line(img,(x-44,y-44*sign),(x+44,y+44*sign),blue,5)
                board=put(board,i-1,"X" if n%2 else "O")
                matrix=cv2.getPerspectiveTransform(np.float32([[0,0],[639,0],[639,639],[0,639]]),
                                                   np.float32([[150,35],[770,104],[690,638],[40,600]]))
                frame=cv2.warpPerspective(img,matrix,(840,680),borderValue=(138,161,185))
                self.assertEqual(tuple(detect(frame)),board)
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"board.png"
                cv2.imencode(".png",frame)[1].tofile(str(path))
                self.assertEqual(scan_board({"file":str(path)},Event()),board)
        with self.assertRaises(ValueError):detect(np.full_like(img,245))

    def test_audio_independence(self):
        for score in (WIN,OTHER):
            signal=waveform(score,44100,Event())
            for delay in (0,12000,26000,35000):
                audio=np.pad(signal,(delay,0))[:len(signal)]
                self.assertEqual(listen(audio,44100,score),score.keys)
            self.assertEqual(listen(np.zeros_like(signal),44100,score),(None,)*4)
        self.assertEqual(listen(waveform(OTHER,44100,Event()),44100,WIN),OTHER.keys)

    def test_screen_all_endings(self):
        root=tk.Tk()
        root.attributes("-alpha",0)
        desk=ChessDesk(root)
        root.update()
        def wait():
            end=time.monotonic()+4
            while desk.busy and time.monotonic()<end:
                root.update()
                time.sleep(.01)
            self.assertFalse(desk.busy)
        def music(score,token,*,microphone,on_start):
            self.assertFalse(microphone)
            on_start()
            return listen(waveform(score,44100,token),44100,score)
        try:
            with tempfile.TemporaryDirectory() as tmp,patch("jarvis_app.chess_desk.PROJECT",Path(tmp)),patch(
                    "jarvis_app.chess_desk.perform",side_effect=music) as audio:
                for result,moves in GAMES.items():
                    desk._new()
                    for k in moves[::2]:
                        x,y,d=desk.geometry
                        desk.click(SimpleNamespace(x=x+((k-1)%3+.5)*d,y=y+((k-1)//3+.5)*d))
                        wait()
                    self.assertEqual(desk.game.outcome[0],result)
                    self.assertEqual(desk.heard,(WIN if result=="X" else OTHER).keys)
                self.assertEqual(audio.call_count,3)
                self.assertEqual(desk.scoreboard,dict(X=1,O=1,draw=1))
        finally:
            desk.close()
