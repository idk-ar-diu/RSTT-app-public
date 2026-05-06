Set WshShell = CreateObject("WScript.Shell")
Set Fso = CreateObject("Scripting.FileSystemObject")

ScriptDir = Fso.GetParentFolderName(WScript.ScriptFullName)
BatPath = """" & Fso.BuildPath(ScriptDir, "run.bat") & """"

WshShell.Run BatPath, 0, False
