from pathlib import Path
import subprocess
import tempfile

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget


class CouinaudPIVelez(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Couinaud PI Vélez"
        parent.categories = ["Segmentation"]
        parent.contributors = ["Modelo de Fabricio Vélez (UNC)"]
        parent.helpText = "Cascada de dos U-Net 3D. Prototipo de investigación para TC en HU."


NOMBRES = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
COLORES = [(0.82, 0.33, 0.36), (0.98, 0.62, 0.26), (0.94, 0.82, 0.32),
           (0.39, 0.72, 0.48), (0.28, 0.72, 0.75), (0.39, 0.54, 0.86),
           (0.66, 0.48, 0.80), (0.85, 0.55, 0.69)]


def importar(source, folder):
    created = []
    missing = []
    try:
        for filename, title, names, colors in [
            ("liver_mask.nii.gz", "Hígado", ["Hígado"], [(0.72, 0.41, 0.29)]),
            ("couinaud_pred.nii.gz", "Couinaud", NOMBRES, COLORES),
        ]:
            volume = slicer.util.loadVolume(str(folder / filename), {"show": False})
            try:
                matrices = []
                for item in (volume, source):
                    matrix = vtk.vtkMatrix4x4()
                    item.GetIJKToRASMatrix(matrix)
                    matrices.append(slicer.util.arrayFromVTKMatrix(matrix))
                if (volume.GetImageData().GetDimensions() != source.GetImageData().GetDimensions()
                        or not np.allclose(*matrices, atol=1e-4, rtol=1e-6)):
                    raise ValueError("La geometría importada difiere de la TC.")
                values = slicer.util.arrayFromVolume(volume)
                node = slicer.mrmlScene.AddNewNodeByClass(
                    "vtkMRMLSegmentationNode", f"{source.GetName()} · {title} (Vélez)")
                created.append(node)
                node.CreateDefaultDisplayNodes()
                node.SetReferenceImageGeometryParameterFromVolumeNode(source)
                for label, (name, color) in enumerate(zip(names, colors), 1):
                    segment = node.GetSegmentation().AddEmptySegment(f"label_{label}", name, color)
                    mask = (values == label).astype(np.uint8)
                    if mask.any():
                        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, node, segment, source)
                    else:
                        missing.append(name)
                node.GetDisplayNode().SetVisibility(title == "Couinaud")
            finally:
                slicer.mrmlScene.RemoveNode(volume)
        created[-1].CreateClosedSurfaceRepresentation()
    except Exception:
        for node in created:
            slicer.mrmlScene.RemoveNode(node)
        raise
    return missing


class CouinaudPIVelezWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.process = None
        self.runner = Path(__file__).resolve().parent / "Recursos" / "ejecutar.py"
        self.repo = self.runner.parents[2]
        self.folder = None
        self.log = None
        form = qt.QFormLayout()
        self.layout.addLayout(form)
        self.ct = slicer.qMRMLNodeComboBox()
        self.ct.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.ct.showChildNodeTypes = False
        self.ct.addEnabled = self.ct.removeEnabled = False
        self.ct.setMRMLScene(slicer.mrmlScene)
        form.addRow("TC original en HU", self.ct)
        self.env = ctk.ctkPathLineEdit()
        self.env.filters = ctk.ctkPathLineEdit.Files
        saved = str(qt.QSettings().value("CouinaudPIVelez/Python", "") or "")
        options = [self.repo / ".venv/Scripts/python.exe", self.repo / ".venv/bin/python"]
        self.env.currentPath = saved if Path(saved).is_file() else next(
            (str(path) for path in options if path.is_file()), "")
        form.addRow("Python del modelo", self.env)
        self.device = qt.QComboBox()
        self.device.addItems(["CPU", "CUDA"])
        form.addRow("Procesador", self.device)
        self.run = qt.QPushButton("Segmentar hígado y Couinaud")
        form.addRow(self.run)
        self.status = qt.QLabel("Uso en investigación. Seleccioná una TC.")
        self.status.wordWrap = True
        form.addRow(self.status)
        self.layout.addStretch(1)
        self.timer = qt.QTimer()
        self.timer.setInterval(400)
        self.timer.connect("timeout()", self.check)
        self.run.connect("clicked()", self.start)

    def start(self):
        if self.process is not None:
            return
        try:
            self.source = self.ct.currentNode()
            python = Path(self.env.currentPath)
            if not self.source or not self.source.GetImageData() or not python.is_file():
                raise ValueError("Seleccioná una TC cargada y el ejecutable Python del entorno.")
            if not (self.repo / "src/inference/concatenado_v3.py").is_file():
                raise FileNotFoundError("Copiá IntegracionSlicer dentro de PI-Velez-Final-main, al lado de src.")
            for name in ("higado.pth", "couinaud.pth"):
                if not (self.repo / "pesos" / name).is_file():
                    raise FileNotFoundError(f"Copiá tu checkpoint a pesos/{name} dentro del repositorio.")
            if self.source.GetParentTransformNode():
                raise ValueError("La TC tiene una transformación activa. Usá una copia con la transformación aplicada.")
            self.sourceTime = self.source.GetMTime()
            self.imageTime = self.source.GetImageData().GetMTime()
            qt.QSettings().setValue("CouinaudPIVelez/Python", str(python))
            self.folder = tempfile.TemporaryDirectory(prefix="couinaud-")
            folder = Path(self.folder.name)
            ct = folder / "ct.nii.gz"
            if not slicer.util.exportNode(self.source, str(ct), {}):
                raise RuntimeError("Falló la exportación de la TC.")
            self.sourceTime = self.source.GetMTime()
            self.log = (folder / "proceso.log").open("w", encoding="utf-8")
            env = slicer.util.startupEnvironment()
            env["PYTHONIOENCODING"] = "utf-8"
            self.process = subprocess.Popen(
                [str(python), str(self.runner), str(ct), str(folder), self.device.currentText.lower()],
                env=env, stdout=self.log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.run.enabled = False
            self.status.text = "Segmentando en esta computadora…"
            self.timer.start()
        except Exception as error:
            self.release()
            self.status.text = str(error)

    def check(self):
        if self.process is None or self.process.poll() is None:
            return
        self.timer.stop()
        folder = Path(self.folder.name)
        try:
            if self.process.returncode:
                details = (folder / "proceso.log").read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(details.strip().splitlines()[-1] if details.strip() else "El proceso se interrumpió.")
            if (not self.source.GetScene() or self.source.GetParentTransformNode() or
                    self.source.GetMTime() != self.sourceTime or
                    self.source.GetImageData().GetMTime() != self.imageTime):
                raise RuntimeError("La TC cambió durante la ejecución. Volvé a seleccionarla y repetí la prueba.")
            missing = importar(self.source, folder)
            manager = slicer.app.layoutManager()
            view = manager.threeDWidget(0) if manager and manager.threeDViewCount else None
            if view:
                view.threeDView().resetFocalPoint()
            self.status.text = "Listo. Revisá las máscaras en los tres planos. Guardalas desde File → Save."
            if missing:
                self.status.text += " Etiquetas vacías: " + ", ".join(missing) + "."
        except Exception as error:
            self.status.text = str(error)
        finally:
            self.release()

    def release(self):
        self.timer.stop()
        if self.log:
            self.log.close()
        if self.folder:
            self.folder.cleanup()
        self.process = self.folder = self.log = None
        self.run.enabled = True

    def cleanup(self):
        if self.process and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        self.release()
