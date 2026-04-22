Set shell = CreateObject("WScript.Shell")
scriptDir = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
command = Chr(34) & scriptDir & "\.venv\Scripts\python.exe" & Chr(34) & " " & Chr(34) & scriptDir & "\app.py" & Chr(34)
shell.Run command, 0, False
Set shell = Nothing
