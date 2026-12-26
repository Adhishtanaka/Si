// Draws the app icon: five voice bars on a dark tile. usage: swift icon.swift <folder.iconset>
import AppKit
let folder = CommandLine.arguments[1]
func draw(_ px: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let s = CGFloat(px) / 1024
    let tile = NSBezierPath(roundedRect: NSRect(x: 100 * s, y: 100 * s, width: 824 * s, height: 824 * s), xRadius: 185 * s, yRadius: 185 * s)
    NSGradient(starting: NSColor(srgbRed: 0.16, green: 0.15, blue: 0.17, alpha: 1), ending: NSColor(srgbRed: 0.07, green: 0.06, blue: 0.08, alpha: 1))!.draw(in: tile, angle: -90)
    NSColor(srgbRed: 1, green: 0.42, blue: 0.24, alpha: 1).setFill()
    for (i, h) in [170, 330, 480, 270, 140].enumerated() {
        NSBezierPath(roundedRect: NSRect(x: CGFloat(262 + i * 110) * s, y: CGFloat(512 - h / 2) * s, width: 60 * s, height: CGFloat(h) * s), xRadius: 30 * s, yRadius: 30 * s).fill()
    }
    return rep.representation(using: .png, properties: [:])!
}
for size in [16, 32, 128, 256, 512] {
    try! draw(size).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size).png"))
    try! draw(size * 2).write(to: URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size)@2x.png"))
}
