// Draws the app icon and the menu bar icon: the word "Dex".
// usage: swift icon.swift <folder.iconset> <menubar.png>
import AppKit

func picture(_ px: Int, _ draw: (CGContext) -> Void) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let c = NSGraphicsContext.current!.cgContext
    c.scaleBy(x: CGFloat(px) / 1024, y: CGFloat(px) / 1024)
    draw(c)
    return rep.representation(using: .png, properties: [:])!
}

/// The word "Dex" in letters of its own, `width` wide and in the middle.
func mark(_ c: CGContext, _ color: NSColor, width: CGFloat) {
    let line: CGFloat = 80
    c.saveGState()
    let scale = width / (932 + line)
    c.translateBy(x: 512, y: 512); c.scaleBy(x: scale, y: scale); c.translateBy(x: -466, y: -180)
    c.setStrokeColor(color.cgColor); c.setLineWidth(line); c.setLineCap(.round); c.setLineJoin(.round)
    c.move(to: CGPoint(x: 0, y: 0)); c.addLine(to: CGPoint(x: 60, y: 0)) // D
    c.addArc(center: CGPoint(x: 60, y: 180), radius: 180, startAngle: -.pi / 2, endAngle: .pi / 2, clockwise: false)
    c.addLine(to: CGPoint(x: 0, y: 360)); c.closePath()
    let e = CGPoint(x: 492, y: 134) // e
    c.move(to: CGPoint(x: e.x - 134, y: e.y)); c.addLine(to: CGPoint(x: e.x + 134, y: e.y))
    c.addArc(center: e, radius: 134, startAngle: 0, endAngle: 1.76 * .pi, clockwise: false)
    c.move(to: CGPoint(x: 746, y: 0)); c.addLine(to: CGPoint(x: 932, y: 268)) // x
    c.move(to: CGPoint(x: 746, y: 268)); c.addLine(to: CGPoint(x: 932, y: 0))
    c.strokePath()
    c.restoreGState()
}

func icon(_ c: CGContext) {
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    NSGradient(starting: NSColor(srgbRed: 0.15, green: 0.14, blue: 0.14, alpha: 1), ending: NSColor(srgbRed: 0.04, green: 0.035, blue: 0.035, alpha: 1))!.draw(in: tile, angle: -60)
    mark(c, NSColor(srgbRed: 1, green: 0.42, blue: 0.24, alpha: 1), width: 610)
}

let folder = CommandLine.arguments[1]
for size in [16, 32, 128, 256, 512] {
    try! picture(size, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size).png"))
    try! picture(size * 2, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size)@2x.png"))
}
let whole = NSBitmapImageRep(data: picture(96) { c in mark(c, .black, width: 1000) })!.cgImage!
let menuBar = NSBitmapImageRep(cgImage: whole.cropping(to: CGRect(x: 0, y: 26, width: 96, height: 44))!)
try! menuBar.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
