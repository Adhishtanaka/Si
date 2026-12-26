// Draws the app icon and the menu bar icon: a D with a pointer in it, and voice bars that lead into it.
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

func mark(_ c: CGContext, _ color: NSColor) {
    let (x, top, bottom, r): (CGFloat, CGFloat, CGFloat, CGFloat) = (412, 770, 254, 258)
    c.beginTransparencyLayer(auxiliaryInfo: nil)
    c.setFillColor(color.cgColor)
    c.move(to: CGPoint(x: x + 60, y: bottom))
    c.addArc(center: CGPoint(x: x + 150, y: 512), radius: r, startAngle: -.pi / 2, endAngle: .pi / 2, clockwise: false)
    c.addArc(tangent1End: CGPoint(x: x, y: top), tangent2End: CGPoint(x: x, y: bottom), radius: 60)
    c.addArc(tangent1End: CGPoint(x: x, y: bottom), tangent2End: CGPoint(x: x + 60, y: bottom), radius: 60)
    c.closePath(); c.fillPath()
    for (left, height) in [(196.0, 150.0), (300.0, 320.0)] {
        c.addPath(CGPath(roundedRect: CGRect(x: left, y: 512 - height / 2, width: 68, height: height), cornerWidth: 34, cornerHeight: 34, transform: nil))
    }
    c.fillPath()
    c.setBlendMode(.clear)
    c.addLines(between: [(516, 652), (516, 372), (592, 440), (724, 446)].map { CGPoint(x: $0.0, y: $0.1) })
    c.closePath()
    c.setLineWidth(40); c.setLineJoin(.round)
    c.drawPath(using: .fillStroke)
    c.endTransparencyLayer()
}

func icon(_ c: CGContext) {
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    NSGradient(starting: NSColor(srgbRed: 1, green: 0.55, blue: 0.33, alpha: 1), ending: NSColor(srgbRed: 0.93, green: 0.24, blue: 0.27, alpha: 1))!.draw(in: tile, angle: -60)
    mark(c, NSColor(srgbRed: 1, green: 0.96, blue: 0.93, alpha: 1))
}

let folder = CommandLine.arguments[1]
for size in [16, 32, 128, 256, 512] {
    try! picture(size, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size).png"))
    try! picture(size * 2, icon).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size)@2x.png"))
}
let menuBar = picture(54) { c in
    c.translateBy(x: 512, y: 512); c.scaleBy(x: 1.5, y: 1.5); c.translateBy(x: -508, y: -512)
    mark(c, .black)
}
try! menuBar.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
