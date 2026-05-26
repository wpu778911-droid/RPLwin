from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from xml.sax.saxutils import escape


REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = REPO_ROOT / "mujoco_xml" / "URDF1500" / "URDF1500.urdf"
OUT_PATH = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_urdf1500.xml"

WHEEL_STEER_JOINTS = {
    "FR": "chassis_rf_wheel_Link_1_chassis_base_link_HJ_1",
    "RR": "chassis_rb_wheel_Link_1_chassis_base_link_HJ_1",
    "RL": "chassis_Ib_wheel_Link_1_chassis_base_link_HJ_1",
    "FL": "chassis_If_wheel_Link_1_chassis_base_link_HJ_1",
}
WHEEL_DRIVE_JOINTS = {
    "FR": "chassis_rf_wheel_Link_2_chassis_rf_wheel_Link_1_HJ_1",
    "RR": "chassis_rb_wheel_Link_2_chassis_rb_wheel_Link_1_HJ_1",
    "RL": "chassis_Ib_wheel_Link_2_chassis_Ib_wheel_Link_1_HJ_1",
    "FL": "chassis_If_wheel_Link_2_chassis_If_wheel_Link_1_HJ_1",
}
RENAMED_JOINTS = {
    **{src: f"steer_{wheel.lower()}" for wheel, src in WHEEL_STEER_JOINTS.items()},
    **{src: f"drive_{wheel.lower()}" for wheel, src in WHEEL_DRIVE_JOINTS.items()},
}
DRIVE_LINKS = {
    "chassis_rf_wheel_Link_2",
    "chassis_rb_wheel_Link_2",
    "chassis_Ib_wheel_Link_2",
    "chassis_If_wheel_Link_2",
}


def _floats(text: Optional[str], default: Tuple[float, ...]) -> Tuple[float, ...]:
    if not text:
        return default
    return tuple(float(x) for x in text.split())


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _num(value: str) -> str:
    return f"{float(value):.9g}"


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name)


def _origin(elem: Optional[ET.Element]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if elem is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyz = _floats(elem.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _floats(elem.get("rpy"), (0.0, 0.0, 0.0))
    return xyz, rpy


def _mesh_path(filename: str) -> str:
    path = Path(filename.replace("\\", "/"))
    if path.parts and path.parts[0].lower() == "package:":
        path = Path(*path.parts[1:])
    if path.parts and path.parts[0] == "meshes_simplified_1500":
        path = Path("URDF1500") / path
    elif not str(path).startswith("URDF1500/"):
        path = Path("URDF1500") / "meshes_simplified_1500" / path.name
    return path.as_posix()


class MjcfBuilder:
    def __init__(self, urdf_path: Path, out_path: Path):
        self.urdf_path = urdf_path
        self.out_path = out_path
        self.urdf_dir = urdf_path.parent
        self.tree = ET.parse(urdf_path)
        self.robot = self.tree.getroot()
        self.links: Dict[str, ET.Element] = {
            link.get("name"): link for link in self.robot.findall("link") if link.get("name")
        }
        self.children: Dict[str, List[ET.Element]] = defaultdict(list)
        child_links = set()
        for joint in self.robot.findall("joint"):
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                continue
            parent_name = parent.get("link")
            child_name = child.get("link")
            if not parent_name or not child_name:
                continue
            self.children[parent_name].append(joint)
            child_links.add(child_name)
        roots = [name for name in self.links if name not in child_links]
        if "base_footprint" in self.links:
            self.root_link = "base_footprint"
        elif roots:
            self.root_link = roots[0]
        else:
            raise RuntimeError("URDF has no root link.")
        self.assets: Dict[Tuple[str, Tuple[float, float, float]], str] = {}
        self.asset_lines: List[str] = []

    def build(self) -> str:
        robot_lines = self._emit_link_body(self.root_link, 5, body_name="urdf1500_base_footprint")
        self.asset_lines.sort()
        lines = [
            '<mujoco model="chassis_car_sim_swerve_mpc_robot_urdf1500">',
            '  <compiler angle="radian" coordinate="local" autolimits="true"/>',
            '  <option timestep="0.005" integrator="Euler" gravity="0 0 -9.81"/>',
            '  <size njmax="4000" nconmax="4000"/>',
            "",
            "  <asset>",
            '    <texture name="tex_checker" type="2d" builtin="checker" width="1024" height="1024" rgb1="0.22 0.22 0.22" rgb2="0.32 0.32 0.32"/>',
            '    <material name="mat_ground" texture="tex_checker" texrepeat="100 100" reflectance="0.05"/>',
            *self.asset_lines,
            "  </asset>",
            "",
            "  <default>",
            '    <joint damping="1.0" armature="0.01"/>',
            '    <geom contype="0" conaffinity="0"/>',
            '    <default class="collide">',
            '      <geom contype="1" conaffinity="1" condim="3" friction="1.0 0.05 0.005" solref="0.02 1" solimp="0.9 0.95 0.001"/>',
            "    </default>",
            '    <default class="wheel_contact">',
            '      <geom contype="1" conaffinity="1" condim="6" friction="1.5 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>',
            "    </default>",
            "  </default>",
            "",
            "  <worldbody>",
            '    <light name="sun" directional="true" pos="0 0 5" dir="0 0 -1"/>',
            '    <geom name="ground" type="plane" size="200 200 0.1" class="collide" material="mat_ground"/>',
            "",
            '    <body name="target_ball" pos="0 0 0.55" mocap="true">',
            '      <geom name="target_ball_geom" type="capsule" size="0.035 0.18" rgba="1 0.05 0.02 0.9" contype="0" conaffinity="0"/>',
            '      <geom name="target_ground_shadow" type="cylinder" pos="0 0 -0.53" size="0.12 0.003" rgba="1 0.05 0.02 0.28" contype="0" conaffinity="0"/>',
            '      <site name="target_marker" pos="0 0 0.22" size="0.07" rgba="1 0.05 0.02 1"/>',
            "    </body>",
            "",
            '    <body name="follow_ref" pos="0 0 0.55" mocap="true">',
            '      <geom name="follow_ref_geom" type="capsule" size="0.03 0.16" rgba="0.05 0.35 1 0.85" contype="0" conaffinity="0"/>',
            '      <geom name="follow_ground_shadow" type="cylinder" pos="0 0 -0.53" size="0.10 0.003" rgba="0.05 0.35 1 0.25" contype="0" conaffinity="0"/>',
            '      <site name="follow_marker" pos="0 0 0.20" size="0.06" rgba="0.05 0.35 1 1"/>',
            "    </body>",
            "",
            '    <body name="base_x" pos="0 0 0">',
            '      <inertial pos="0 0 0" mass="0.05" diaginertia="5e-4 5e-4 5e-4"/>',
            '      <joint name="joint_x" type="slide" axis="1 0 0" damping="0.05" frictionloss="0.0" range="-100 100"/>',
            "",
            '      <body name="base_y" pos="0 0 0">',
            '        <inertial pos="0 0 0" mass="0.05" diaginertia="5e-4 5e-4 5e-4"/>',
            '        <joint name="joint_y" type="slide" axis="0 1 0" damping="0.05" frictionloss="0.0" range="-100 100"/>',
            "",
            '        <body name="base" pos="0 0 0">',
            '          <joint name="joint_yaw" type="hinge" axis="0 0 1" damping="0.05" frictionloss="0.0"/>',
            '          <inertial pos="0 0 0.25" mass="0.05" diaginertia="5e-4 5e-4 5e-4"/>',
            '          <site name="base_center" pos="0 0 0.25" size="0.03" rgba="0.1 1 0.1 0.8"/>',
            *robot_lines,
            "        </body>",
            "      </body>",
            "    </body>",
            "  </worldbody>",
            "",
            "  <actuator>",
            '    <position name="act_steer_fl" joint="steer_fl" kp="80" ctrlrange="-2.96706 2.96706"/>',
            '    <position name="act_steer_fr" joint="steer_fr" kp="80" ctrlrange="-2.96706 2.96706"/>',
            '    <position name="act_steer_rl" joint="steer_rl" kp="80" ctrlrange="-2.96706 2.96706"/>',
            '    <position name="act_steer_rr" joint="steer_rr" kp="80" ctrlrange="-2.96706 2.96706"/>',
            "",
            '    <velocity name="act_drive_fl" joint="drive_fl" kv="80" ctrlrange="-5.0 5.0" forcelimited="true" forcerange="-120 120"/>',
            '    <velocity name="act_drive_fr" joint="drive_fr" kv="80" ctrlrange="-5.0 5.0" forcelimited="true" forcerange="-120 120"/>',
            '    <velocity name="act_drive_rl" joint="drive_rl" kv="80" ctrlrange="-5.0 5.0" forcelimited="true" forcerange="-120 120"/>',
            '    <velocity name="act_drive_rr" joint="drive_rr" kv="80" ctrlrange="-5.0 5.0" forcelimited="true" forcerange="-120 120"/>',
            "  </actuator>",
            "",
            "  <sensor>",
            '    <jointpos name="sens_x" joint="joint_x"/>',
            '    <jointpos name="sens_y" joint="joint_y"/>',
            '    <jointpos name="sens_yaw" joint="joint_yaw"/>',
            '    <jointvel name="sens_vx" joint="joint_x"/>',
            '    <jointvel name="sens_vy" joint="joint_y"/>',
            '    <jointvel name="sens_wz" joint="joint_yaw"/>',
            "",
            '    <jointpos name="sens_steer_fr" joint="steer_fr"/>',
            '    <jointpos name="sens_steer_rr" joint="steer_rr"/>',
            '    <jointpos name="sens_steer_rl" joint="steer_rl"/>',
            '    <jointpos name="sens_steer_fl" joint="steer_fl"/>',
            "",
            '    <jointvel name="sens_drive_fr" joint="drive_fr"/>',
            '    <jointvel name="sens_drive_rr" joint="drive_rr"/>',
            '    <jointvel name="sens_drive_rl" joint="drive_rl"/>',
            '    <jointvel name="sens_drive_fl" joint="drive_fl"/>',
            "  </sensor>",
            "</mujoco>",
            "",
        ]
        return "\n".join(lines)

    def write(self) -> None:
        xml = self.build()
        self.out_path.write_text(xml, encoding="utf-8")

    def _emit_link_body(
        self,
        link_name: str,
        indent: int,
        *,
        parent_joint: Optional[ET.Element] = None,
        body_name: Optional[str] = None,
    ) -> List[str]:
        link = self.links[link_name]
        pad = "  " * indent
        attrs = [f'name="{escape(body_name or link_name)}"']
        if parent_joint is not None:
            pos, euler = _origin(parent_joint.find("origin"))
            attrs.append(f'pos="{_fmt(pos)}"')
            if any(abs(v) > 1e-12 for v in euler):
                attrs.append(f'euler="{_fmt(euler)}"')
        lines = [f"{pad}<body {' '.join(attrs)}>"]

        joint_line = self._joint_line(parent_joint, indent + 1)
        if joint_line:
            lines.append(joint_line)
        lines.extend(self._inertial_lines(link, indent + 1))
        lines.extend(self._visual_lines(link, link_name, indent + 1))
        if link_name == "chassis_base_link":
            lines.append(
                f'{pad}  <geom name="urdf1500_chassis_collision" type="box" class="collide" pos="0 0 0.23" size="0.42 0.34 0.09" rgba="0.2 0.5 0.9 0.16"/>'
            )
        if link_name in DRIVE_LINKS:
            lines.append(
                f'{pad}  <geom name="{escape(link_name)}_wheel_contact" type="cylinder" size="0.07 0.0495" quat="0.70710678 0.70710678 0 0" class="wheel_contact" rgba="0.03 0.03 0.03 0.35"/>'
            )

        for joint in self.children.get(link_name, []):
            child = joint.find("child")
            if child is None or not child.get("link"):
                continue
            lines.extend(
                self._emit_link_body(
                    child.get("link"),
                    indent + 1,
                    parent_joint=joint,
                )
            )
        lines.append(f"{pad}</body>")
        return lines

    def _joint_line(self, joint: Optional[ET.Element], indent: int) -> Optional[str]:
        if joint is None:
            return None
        name = joint.get("name", "")
        mapped = RENAMED_JOINTS.get(name)
        if not mapped:
            return None
        axis_elem = joint.find("axis")
        axis = _floats(axis_elem.get("xyz") if axis_elem is not None else None, (0.0, 0.0, 1.0))
        pad = "  " * indent
        if mapped.startswith("steer_"):
            return (
                f'{pad}<joint name="{mapped}" type="hinge" axis="{_fmt(axis)}" '
                'range="-2.96706 2.96706" damping="0.8"/>'
            )
        return f'{pad}<joint name="{mapped}" type="hinge" axis="{_fmt(axis)}" damping="0.05" armature="0.02"/>'

    def _inertial_lines(self, link: ET.Element, indent: int) -> List[str]:
        inertial = link.find("inertial")
        if inertial is None:
            return []
        mass_elem = inertial.find("mass")
        inertia_elem = inertial.find("inertia")
        if mass_elem is None or inertia_elem is None or mass_elem.get("value") is None:
            return []
        mass = float(mass_elem.get("value"))
        if mass <= 1e-9:
            return []
        pos, euler = _origin(inertial.find("origin"))
        diag = (
            inertia_elem.get("ixx", "0"),
            inertia_elem.get("iyy", "0"),
            inertia_elem.get("izz", "0"),
        )
        attrs = [
            f'pos="{_fmt(pos)}"',
            f'mass="{_num(str(mass))}"',
            f'diaginertia="{_fmt(float(v) for v in diag)}"',
        ]
        if any(abs(v) > 1e-12 for v in euler):
            attrs.insert(1, f'euler="{_fmt(euler)}"')
        return [f'{"  " * indent}<inertial {" ".join(attrs)}/>']

    def _visual_lines(self, link: ET.Element, link_name: str, indent: int) -> List[str]:
        lines: List[str] = []
        for idx, visual in enumerate(link.findall("visual")):
            geometry = visual.find("geometry")
            mesh = geometry.find("mesh") if geometry is not None else None
            if mesh is None or not mesh.get("filename"):
                continue
            filename = _mesh_path(mesh.get("filename"))
            scale = _floats(mesh.get("scale"), (1.0, 1.0, 1.0))
            mesh_name = self._asset_name(filename, scale)
            pos, euler = _origin(visual.find("origin"))
            rgba = "0.8 0.8 0.8 1"
            material = visual.find("material")
            color = material.find("color") if material is not None else None
            if color is not None and color.get("rgba"):
                rgba = color.get("rgba")
            attrs = [
                f'name="{escape(_safe_name(link_name))}_visual_{idx}"',
                'type="mesh"',
                f'mesh="{mesh_name}"',
                f'pos="{_fmt(pos)}"',
                f'rgba="{rgba}"',
                'contype="0"',
                'conaffinity="0"',
            ]
            if any(abs(v) > 1e-12 for v in euler):
                attrs.insert(4, f'euler="{_fmt(euler)}"')
            lines.append(f'{"  " * indent}<geom {" ".join(attrs)}/>')
        return lines

    def _asset_name(self, filename: str, scale: Tuple[float, float, float]) -> str:
        key = (filename, scale)
        if key in self.assets:
            return self.assets[key]
        stem = _safe_name(Path(filename).stem)
        name = f"mesh_{stem}"
        suffix = 1
        used = set(self.assets.values())
        while name in used:
            suffix += 1
            name = f"mesh_{stem}_{suffix}"
        self.assets[key] = name
        self.asset_lines.append(
            f'    <mesh name="{name}" file="{filename}" scale="{_fmt(scale)}"/>'
        )
        return name


def main() -> None:
    if not URDF_PATH.exists():
        raise FileNotFoundError(f"URDF not found: {URDF_PATH}")
    builder = MjcfBuilder(URDF_PATH, OUT_PATH)
    builder.write()
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
