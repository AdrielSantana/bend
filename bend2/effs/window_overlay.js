// Window
// ======

function window_overlay(window, width, height, image) {
  return io_tup(window, image);
}

io_eff(CID(Window.overlay), window_overlay);
