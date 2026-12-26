// Draws the app icon and the menu bar icon: the word "Si".
// usage: swift icon.swift <folder.iconset> <menubar.png> <JetBrainsMono-Bold.ttf>
import AppKit

func picture(_ px: Int, _ draw: (CGContext) -> Void) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let c = NSGraphicsContext.current!.cgContext
    c.scaleBy(x: CGFloat(px) / 1024, y: CGFloat(px) / 1024)
    draw(c)
    return rep.representation(using: .png, properties: [:])!
}

/// The word "Si", `width` wide and in the middle.
func mark(_ c: CGContext, _ color: NSColor, width: CGFloat) {
    let data = CGDataProvider(url: URL(fileURLWithPath: CommandLine.arguments[3]) as CFURL)!
    let font = CTFontCreateWithGraphicsFont(CGFont(data)!, 1000, nil, nil)
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: "Si", attributes: [.font: font, .foregroundColor: color]))
    let box = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
    c.saveGState()
    c.translateBy(x: 512, y: 512); c.scaleBy(x: width / box.width, y: width / box.width); c.translateBy(x: -box.midX, y: -box.midY)
    c.textPosition = .zero
    CTLineDraw(line, c)
    c.restoreGState()
}

func icon(_ c: CGContext) {
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    NSGradient(starting: NSColor(srgbRed: 0.15, green: 0.14, blue: 0.14, alpha: 1), ending: NSColor(srgbRed: 0.04, green: 0.035, blue: 0.035, alpha: 1))!.draw(in: tile, angle: -60)
    mark(c, NSColor.white, width: 480)
}

let folder = CommandLine.arguments[1]
for size in [16, 32, 128, 256, 512] {
    try! picture(size, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size).png"))
    try! picture(size * 2, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size)@2x.png"))
}
let whole = NSBitmapImageRep(data: picture(96) { c in mark(c, .black, width: 560) })!.cgImage!
let menuBar = NSBitmapImageRep(cgImage: whole.cropping(to: CGRect(x: 20, y: 26, width: 56, height: 44))!)
try! menuBar.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
