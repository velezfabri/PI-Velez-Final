# Publicar los pesos de la cascada

1. En Mendieta, localizá el `best.pth` de `Liver_binary_3D_v3_HP4_splitcorregido` y el `best.pth` de `multiclass_3D_solohigadomask_v3_HP1_splitcorregido`. Compará sus SHA-256 con `weights/liver_best.pth` y `weights/couinaud_best.pth` mediante `sha256sum`. Si coinciden, podés usar esas copias. Si difieren, usá los archivos de las carpetas originales de las corridas documentadas. Para atribuir a esa pareja los resultados de una inferencia anterior, verificá las rutas efectivas de `--liver_ckpt` y `--couinaud_ckpt`. El valor por defecto del CLI para Couinaud apunta a HP4, y el módulo de Slicer usa el archivo explícito preparado para la release.
2. En VS Code conectado por SSH, descargá esos dos archivos a tu computadora y guardalos con nombres distintos. En la raíz del repositorio actualizado ejecutá **Preparar_PI_Velez.cmd** y luego, desde PowerShell, usá tus rutas de origen:

   ```powershell
   .\.venv\Scripts\python.exe IntegracionSlicer\Recursos\exportar_pesos.py --higado "C:\Modelos\higado_best.pth" --couinaud "C:\Modelos\couinaud_best.pth" --salida pesos_release
   ```

   El comando verifica que los pesos coincidan con la U-Net binaria de hígado y la U-Net de nueve clases de Couinaud, y genera dos archivos con los parámetros de los modelos. También imprime sus SHA-256. Si falla la validación de arquitectura, revisá si elegiste los experimentos correctos. Confirmá la procedencia por los nombres de las corridas y sus hiperparámetros.
3. Subí e integrá los cambios de código y README a GitHub. En **Releases → Draft a new release**, usá el tag **v1.0.0**, seleccioná el commit actualizado y adjuntá **higado.pth** y **couinaud.pth** desde `pesos_release`. En la descripción podés incluir el identificador de cada corrida y los SHA-256 impresos en el paso anterior.
4. Publicá la release y verificá que los dos archivos se puedan descargar. Para probar Slicer, descargá el código y ambos pesos desde la release y seguí el [inicio rápido del README](../README.md#inicio-rápido-en-3d-slicer-windows). Usá una TC anonimizada que ya procesaste en Mendieta para comparar orientación y máscaras.

Los únicos archivos que se adjuntan a la release son los dos pesos exportados. Conservá los checkpoints completos de entrenamiento y las imágenes en su ubicación de trabajo.
