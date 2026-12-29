"""Safe access to a 3MF package (a ZIP archive). Nothing is ever extracted to disk."""
from __future__ import annotations

import posixpath
import zipfile
from xml.parsers import expat

MAX_ENTRY = 4 * 1024**3
MAX_TOTAL = 8 * 1024**3
MAX_RATIO = 1000
MAX_ENTRIES = 20000


class ImportError3MF(ValueError):
    """The file cannot be read. The message is meant for the user."""


class Package:
    def __init__(self, path):
        try:
            self.zip = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as e:
            raise ImportError3MF("This is not a readable 3MF package: %s" % e) from e
        infos = self.zip.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ImportError3MF("The package holds too many files (%d)." % len(infos))
        total = 0
        self.names: dict[str, zipfile.ZipInfo] = {}
        for i in infos:
            total += i.file_size
            if i.flag_bits & 1:
                raise ImportError3MF("The package is encrypted, which is not supported.")
            if i.file_size > MAX_ENTRY or total > MAX_TOTAL:
                raise ImportError3MF("The package expands to an unsafe size.")
            if i.file_size > 10 * 1024**2 and i.file_size > MAX_RATIO * max(i.compress_size, 1):
                raise ImportError3MF("%s has a suspicious compression ratio." % i.filename)
            self.names[self.normal(i.filename).lower()] = i

    @staticmethod
    def normal(name: str) -> str:
        return posixpath.normpath("/" + name.replace("\\", "/")).lstrip("/")

    def has(self, name: str) -> bool:
        return self.normal(name).lower() in self.names

    def read(self, name: str) -> bytes:
        info = self.names.get(self.normal(name).lower())
        if info is None:
            raise ImportError3MF("The package has no %s." % name)
        try:
            with self.zip.open(info) as f:
                data = f.read(info.file_size + 1)
        except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError) as e:
            raise ImportError3MF("%s is damaged: %s" % (name, e)) from e
        if len(data) > info.file_size:
            raise ImportError3MF("%s is larger than it claims to be." % name)
        return data

    def close(self):
        self.zip.close()


def parse_xml(data: bytes, start, end=None, text=None, progress=lambda f: None) -> None:
    """Stream XML. Document types and entities are refused, as 3MF requires."""
    p = expat.ParserCreate()

    def refuse(*_):
        raise ImportError3MF("The file contains a document type declaration, which 3MF does not allow.")
    p.StartDoctypeDeclHandler = refuse
    p.EntityDeclHandler = refuse
    p.StartElementHandler = start
    if end:
        p.EndElementHandler = end
    if text:
        p.CharacterDataHandler = text
        p.buffer_text = True
    try:
        step = 4 * 1024**2
        for at in range(0, len(data), step):
            progress(at / len(data))
            p.Parse(data[at:at + step], False)
        p.Parse(b"", True)
    except expat.ExpatError as e:
        raise ImportError3MF("The XML is damaged: %s" % e) from e
