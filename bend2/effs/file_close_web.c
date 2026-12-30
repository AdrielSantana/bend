// File
// ====

// A file the program wrote goes to the page's save(name, bytes).
EM_JS(void, file_close_save, (int fd), {
  const file = FS.getStream(fd);
  if (file && file.flags & 3 && FS.isFile(file.node.mode)) {
    Module.page.post("save", file.path.slice(1), FS.readFile(file.path));
  }
});

Term file_close_run(Env e, Term* f, IoWork* w) {
  int fd = (int)io_hand_v(f[0]);
  file_close_save(fd);
  close(fd);
  return term_pak(CID(Unit), 0);
}

static void __attribute__((constructor)) file_close_use(void) {
  io_eff(CID(File.close), file_close_run);
}
