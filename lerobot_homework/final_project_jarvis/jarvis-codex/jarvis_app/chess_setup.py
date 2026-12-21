"""Guided read-only teaching, one group at a time. Never writes motor registers."""
import argparse
from datetime import datetime
from pathlib import Path
from threading import Event
from time import sleep

from .arm_route import journal
from .chess_arm import check_scene, compile_routes, required_poses
from .commission import checked_snapshot
from .preflight import capture, load_ranges, save_report
from .robot import RealRobot, RobotError
from .stage.teaching import build, parse_book
from .strict_json import read_config


def groups():
    result={"pen":[("park","支撑停靠位，空爪张开"),("pen_up","张爪移到横放笔杆上方"),
                   ("pen_open","两指在笔杆两侧，避开桌面"),("pen_hold","臂体不变，只合拢到夹笔开度")],
            "board":[("board_view","持笔观察位，空棋盘完整入镜，笔尖离纸")],
            "piano":[("piano_view","放笔后空爪看琴，八个键完整入镜")]}
    for i in range(1,10):
        result[f"cell{i}"]=[(f"cell{i}_{letter}_{z}",corner+action)
            for letter,corner in zip("abcd",("左上","右下","右上","左下"))
            for z,action in (("up","悬空"),("down","轻触纸面"))]
        for stem,msg in (("carry","持笔转到棋盘途中"),("turn","空爪转向琴途中")):
            result[f"{stem}{i}"]=[(f"{stem}{i}",msg+str(i))]
    for i in range(1,9):
        result[f"key{i}"]=[(f"key{i}_up",f"第 {i} 键上方"),(f"key{i}_down",f"第 {i} 键按下")]
    return result


def read_point(robot,ranges,digest,name,output,camera=None):
    def sample():
        report=capture(robot,ranges,digest)
        journal(output,status="sample",name=name,report=report)
        identity=checked_snapshot(report,ranges,digest)
        if identity[0]!=robot.port:
            raise ValueError("读数串口不一致。")
        return report,identity
    first,initial=sample()
    scene=None
    if camera:
        if name=="board_view":
            reading=camera.board(Event())
            if any(reading.board):
                raise ValueError("棋盘参考需要空盘。")
            scene=reading.centers
        elif name=="piano_view":
            scene=camera.piano(Event())
        check_scene(scene,scene,9 if name=="board_view" else 8)
    for _ in range(2):
        sleep(.18)
        _,current=sample()
        if initial!=current:
            raise ValueError("六轴连续读数不一致，未记录该点。请检查支撑和笔杆。")
    return dict(report=first,scene=scene)


def assemble(folder,ranges,digest):
    labels=[label for group in groups().values() for label,_ in group]
    saved={label:read_config(folder/(label+".json"))[0] for label in labels
           if (folder/(label+".json")).exists()}
    missing=[p for p in required_poses() if p not in saved]
    if missing:
        raise ValueError(f"还缺 {len(missing)} 个位置，首先需要 {missing[0]}。")
    data=build([(k,v["report"]) for k,v in saved.items()],ranges,digest)
    book=parse_book(data,ranges,digest)
    compile_routes(book)
    layout=dict(teaching_sha256=book.identity,board=saved["board_view"]["scene"],
                piano=saved["piano_view"]["scene"])
    for label,n in (("board",9),("piano",8)):
        check_scene(layout[label],layout[label],n)
    return data,layout


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--rig",type=Path,default=Path("runtime/chess-rig"))
    parser.add_argument("--group",choices=groups(),default="pen")
    parser.add_argument("--port")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--assemble",action="store_true")
    mode.add_argument("--read-only",action="store_true")
    args=parser.parse_args(argv)
    if bool(args.port)!=args.read_only:
        parser.error("只读采集须明确给出 --read-only 和 --port。离线模式不接受端口。")
    root=args.rig
    folder=root/"points"
    sequence=groups()[args.group]
    try:
        if not args.read_only and not args.assemble:
            for name,desc in sequence:
                state="已有读数" if (folder/(name+".json")).exists() else "待采"
                print(f"{state}  {name}  {desc}")
            print("离线检查完成，未打开设备。")
            return 0
        ranges,digest=load_ranges(root/"ranges.json")
        if args.assemble:
            data,layout=assemble(folder,ranges,digest)
            if (root/"book.json").exists() or (root/"layout.json").exists():
                raise ValueError("已有示教文件，请另建目录保留原记录。")
            save_report(root/"book.json",data)
            save_report(root/"layout.json",layout)
            print("离线编译完成，尚未验收机械动作。")
            return 0
        robot=RealRobot(args.port)
        folder.mkdir(parents=True,exist_ok=True)
        output=root/datetime.now().strftime("teach-%Y%m%d-%H%M%S-%f.jsonl")
        with output.open("x",encoding="utf8") as log:
            try:
                if input("确认已稳固支撑、清场、独立供电、可立即断电。输入 READ 只读预检，其他退出 > ")!="READ":
                    return 2
                report=capture(robot,ranges,digest)
                journal(log,status="preflight",report=report)
                checked_snapshot(report,ranges,digest)
                for name,desc in sequence:
                    path=folder/(name+".json")
                    if path.exists():
                        print("保留已有位置",name)
                        continue
                    visual=name in ("board_view","piano_view")
                    hint="，同时读取外接相机" if visual else ""
                    if input(f"{name}  {desc}。托稳后输入 OK 记录{hint}，其他退出 > ")!="OK":
                        return 2
                    camera=None
                    try:
                        if visual:
                            from .wrist_view import WristView
                            camera=WristView().start()
                        point=read_point(robot,ranges,digest,name,log,camera)
                    finally:
                        if camera:camera.close()
                    # Validate the partial book before committing a new point.
                    names=list(dict.fromkeys(["park","pen_up","pen_open","pen_hold"]))
                    reports=[(k,read_config(folder/(k+".json"))[0]["report"])
                             for k in names if (folder/(k+".json")).exists()]
                    build(reports+[(name,point["report"])],ranges,digest)
                    save_report(path,point)
                    print("已记录",name)
            except BaseException as error:
                journal(log,status="failed",code=getattr(error,"code",type(error).__name__))
                raise
        return 0
    except (OSError,RobotError,ValueError,EOFError,KeyboardInterrupt) as error:
        print(str(error) if isinstance(error,(RobotError,ValueError)) else "采集已中止，请检查配置与现场状态。")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
